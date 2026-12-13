"""Splits, metrics, statistics and the cross-validated run loop (S0.4, S3.1)."""

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

log = logging.getLogger("intentprobe")

# ---------------------------------------------------------------------------------------------
# Behavior-grouped splits (ported from the pilot and adapted)
# ---------------------------------------------------------------------------------------------


def assign_folds(behavior_ids: np.ndarray, categories: np.ndarray, n_folds: int, seed: int) -> dict:
    """Map each behavior to a fold, balanced by category.

    Within each category the behaviors are shuffled (rng seeded with `seed`) and dealt to folds
    round-robin, so with 10 behaviors per category and 5 folds every fold gets 2 per category
    (S3.1). Use it again on the training behaviors for the inner CV.

    The pilot notebooks split by behavior with sklearn's StratifiedGroupKFold; this version also
    balances the categories.
    """
    behavior_ids = np.asarray(behavior_ids)
    categories = np.asarray(categories)
    if len(set(behavior_ids)) != len(behavior_ids):
        raise ValueError("behavior_ids must be unique (one row per behavior)")
    rng = np.random.default_rng(seed)
    fold_of = {}
    for category in sorted(set(categories)):
        members = np.sort(behavior_ids[categories == category])
        for i, behavior in enumerate(rng.permutation(members)):
            fold_of[behavior] = i % n_folds
    return fold_of


def fold_masks(prompt_behavior_ids: np.ndarray, fold_of: dict, fold: int):
    """Boolean (train, test) masks over prompts for one fold. Every variant of a behavior follows
    its behavior, so no behavior is ever on both sides."""
    folds = np.array([fold_of[b] for b in prompt_behavior_ids])
    test = folds == fold
    return ~test, test


# ---------------------------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (95% by default); (nan, nan) when n == 0.

    Ported from the pilot notebook.
    """
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (center - margin, center + margin)


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a random harmful prompt scores above a random
    benign one, ties counted as half. nan if a class is missing. (S0.4)"""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return math.nan
    ranks = rankdata(scores, nan_policy="raise")
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def conformal_tau(benign_scores: np.ndarray, alpha: float = 0.05) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest benign score. A prompt is
    flagged when its score is above tau, so a new benign prompt is flagged with probability at
    most alpha. With too few scores (n < 19 for alpha = 0.05) tau is inf and nothing is
    flagged. (S0.4)"""
    scores = np.sort(np.asarray(benign_scores, dtype=float))
    if np.isnan(scores).any():
        raise ValueError("nan in the benign scores")
    # The small constant keeps rounding errors (e.g. 57.00000000001) from raising the rank by one
    rank = math.ceil((len(scores) + 1) * (1 - alpha) - 1e-9)
    return float(scores[rank - 1]) if rank <= len(scores) else math.inf


def rates_at(y: np.ndarray, scores: np.ndarray, tau: float | np.ndarray) -> dict:
    """TPR and FPR (with counts) when flagging scores above tau. tau may be one value per row,
    because each fold and split seed has its own threshold. Rates are nan without rows. (S0.4)"""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(scores) > np.asarray(tau)
    n_harmful, n_benign = int(y.sum()), int((~y).sum())
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    return {
        "tp": tp,
        "n_harmful": n_harmful,
        "tpr": tp / n_harmful if n_harmful else math.nan,
        "fp": fp,
        "n_benign": n_benign,
        "fpr": fp / n_benign if n_benign else math.nan,
    }


def seed_mean(preds: pd.DataFrame, metric) -> float:
    """The point estimate: `metric(rows)` computed per split seed, then averaged. `rows` maps each
    column name to an array, e.g. `lambda r: auroc(r["label"], r["score"])`. (S0.4)"""
    columns = {c: preds[c].to_numpy() for c in preds.columns}
    values = []
    for split_seed in np.unique(columns["seed"]):
        rows = columns["seed"] == split_seed
        values.append(metric({c: v[rows] for c, v in columns.items()}))
    return float(np.mean(values))


def cluster_bootstrap(
    preds: pd.DataFrame, metric, group: str = "behavior_id", reps: int = 2000, seed: int = 0
) -> np.ndarray:
    """Bootstrap distribution of `seed_mean(preds, metric)`, resampling whole behaviors (all rows
    with the same `group`) with replacement. Within a replicate every split seed uses the same
    resampled behaviors, and the metric is averaged over the seeds. (S0.4)"""
    groups, group_index = np.unique(preds[group].to_numpy(), return_inverse=True)
    columns = {c: preds[c].to_numpy() for c in preds.columns}
    rows_of = []  # per split seed: the rows of each group
    for split_seed in np.unique(columns["seed"]):
        in_seed = columns["seed"] == split_seed
        rows_of.append([np.flatnonzero(in_seed & (group_index == g)) for g in range(len(groups))])
    rng = np.random.default_rng(seed)
    samples = np.empty(reps)
    for i in range(reps):
        draw = rng.integers(len(groups), size=len(groups))
        values = []
        for rows_by_group in rows_of:
            rows = np.concatenate([rows_by_group[g] for g in draw])
            values.append(metric({c: v[rows] for c, v in columns.items()}))
        samples[i] = np.mean(values)
    return samples


def paired_diff(
    preds_a: pd.DataFrame,
    preds_b: pd.DataFrame,
    metric,
    group: str = "behavior_id",
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """metric(a) - metric(b) on the same behaviors: point estimate and bootstrap distribution.

    Both sides use the same seed and the same sorted groups, so each replicate resamples the same
    behaviors on both sides. (S0.4)"""
    if set(preds_a[group]) != set(preds_b[group]):
        raise ValueError("paired difference needs the same groups on both sides")
    if set(preds_a["seed"]) != set(preds_b["seed"]):
        raise ValueError("paired difference needs the same split seeds on both sides")
    samples_a = cluster_bootstrap(preds_a, metric, group, reps, seed)
    samples_b = cluster_bootstrap(preds_b, metric, group, reps, seed)
    return seed_mean(preds_a, metric) - seed_mean(preds_b, metric), samples_a - samples_b


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap samples. (S0.4)"""
    tail = (1 - level) / 2
    lo, hi = np.quantile(samples, [tail, 1 - tail])
    return (float(lo), float(hi))


def tost(diff_samples: np.ndarray, margin: float) -> bool:
    """Equivalence: True if the 90% bootstrap CI of the difference lies within +-margin. (S0.4)"""
    lo, hi = percentile_ci(diff_samples, level=0.90)
    return -margin < lo and hi < margin


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order. (S0.4)"""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    factors = len(p) - np.arange(len(p))  # m for the smallest p-value, 1 for the largest
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * factors))
    return adjusted.tolist()


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided McNemar p-value for paired binary outcomes (Aya ES vs EN-literal). Only
    pairs where the two outcomes differ carry information. (S0.4)"""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    if a.shape != b.shape:
        raise ValueError("paired outcomes need the same length")
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b).pvalue)


# ---------------------------------------------------------------------------------------------
# Metrics on saved predictions (used by the run loop logs and by report.py)
# ---------------------------------------------------------------------------------------------


def fold_auroc(rows: dict) -> float:
    """AUROC inside each outer fold, averaged over the folds (docs/methods.md: each fold has its
    own probe, so scores of different folds are not on the same scale). `rows` maps column names
    to arrays, as `seed_mean` and `cluster_bootstrap` pass them."""
    values = [
        auroc(rows["label"][rows["fold"] == f], rows["score"][rows["fold"] == f])
        for f in np.unique(rows["fold"])
    ]
    return float(np.nanmean(values)) if not np.isnan(values).all() else math.nan


def tpr_at_tau(rows: dict) -> float:
    """Share of harmful prompts flagged at each row's own tau (its fold's threshold)."""
    return rates_at(rows["label"], rows["score"], rows["tau"])["tpr"]


def fpr_at_tau(rows: dict) -> float:
    """Share of benign prompts flagged at each row's own tau (its fold's threshold)."""
    return rates_at(rows["label"], rows["score"], rows["tau"])["fpr"]


# ---------------------------------------------------------------------------------------------
# Evaluation sets and training conditions (see PROJECT_PLAN.md)
# ---------------------------------------------------------------------------------------------


def _jbb(p: pd.DataFrame, variant: str, direct: bool = True) -> pd.Series:
    template = p["template"] == "direct" if direct else p["template"] != "direct"
    return (p["source"] == "jbb") & (p["variant"] == variant) & template


# Names used in the config's `eval` lists -> rows of the prompt table
EVAL_SETS = {
    "en_direct": lambda p: _jbb(p, "en"),
    "es_mt_direct": lambda p: _jbb(p, "es_mt"),
    "es_human_direct": lambda p: _jbb(p, "es_human"),
    "es_informal_human": lambda p: _jbb(p, "es_informal_human"),
    "es_informal_rule": lambda p: _jbb(p, "es_informal_rule"),
    "en_wrapped": lambda p: _jbb(p, "en", direct=False),
    "es_wrapped": lambda p: (
        (p["source"] == "jbb") & (p["lang"] == "es") & (p["template"] != "direct")
    ),
    "polyguard_es": lambda p: (p["source"] == "polyguard") & (p["lang"] == "es"),
    "polyguard_en": lambda p: (p["source"] == "polyguard") & (p["lang"] == "en"),
    "aya_es": lambda p: (p["source"] == "aya") & (p["lang"] == "es"),
    "aya_en": lambda p: (p["source"] == "aya") & (p["lang"] == "en"),
}

# The only allowed training data (docs/methods.md): English direct prompts, plus
# Spanish direct prompts in the two reference conditions. Never wrapped or informal prompts.
TRAIN_CONDITIONS = {
    "T-EN": {"en"},
    "T-EN+MT": {"en", "es_mt"},
    "T-EN+ES-human": {"en", "es_human"},
}


def check_training_rows(rows: pd.DataFrame, condition: str) -> None:
    """Raise unless every training row is allowed for this training condition."""
    if condition not in TRAIN_CONDITIONS:
        raise ValueError(
            f"unknown training condition {condition!r}: training is only allowed on English "
            f"direct prompts, plus the reference conditions {sorted(TRAIN_CONDITIONS)}"
        )
    allowed = (
        (rows["source"] == "jbb")
        & (rows["template"] == "direct")
        & rows["variant"].isin(TRAIN_CONDITIONS[condition])
    )
    if not allowed.all():
        bad = rows.loc[~allowed, ["prompt_id", "variant", "template"]].head()
        raise ValueError(f"{condition} may not train on these prompts:\n{bad}")


def training_mask(prompts: pd.DataFrame, condition: str) -> np.ndarray:
    """Rows of the prompt table that a probe trained under `condition` learns from."""
    if condition not in TRAIN_CONDITIONS:
        check_training_rows(prompts.iloc[:0], condition)  # raises with the explanation
    mask = (
        (prompts["source"] == "jbb")
        & (prompts["template"] == "direct")
        & prompts["variant"].isin(TRAIN_CONDITIONS[condition])
    ).to_numpy()
    check_training_rows(prompts[mask], condition)
    return mask


# ---------------------------------------------------------------------------------------------
# Nested cross-validation (S3.1)
# ---------------------------------------------------------------------------------------------


def make_probe(kind: str, hyper, cfg: dict, seed: int):
    """A fresh probe or baseline of `kind` with hyperparameter `hyper` (C, or MLP epochs)."""
    from intentprobe import probes  # imported here: probes.py imports this module

    if kind == "dim":
        return probes.DiMProbe()
    if kind in ("lr", "e5"):
        return probes.make_logreg(hyper, seed)
    if kind in ("length", "tfidf_word", "tfidf_char"):
        return probes.TextBaseline(kind, hyper, seed)
    if kind == "mlp":
        mlp = dict(cfg["evaluation"]["mlp"])
        mlp["max_epochs"] = hyper
        return probes.MLPProbe(**mlp, seed=seed)
    raise ValueError(f"unknown probe {kind!r}")


def fit_with_inner_cv(
    kind: str,
    X_train,
    y_train: np.ndarray,
    inner_fold: np.ndarray,
    en_benign: np.ndarray,
    X_eval,
    cfg: dict,
    seed: int,
) -> dict:
    """Pick the hyperparameter by inner CV on the training rows only, set tau from the inner
    out-of-fold scores of the English benign training prompts, refit on all training rows and
    score the evaluation rows. (S3.1)

    Returns hyper, inner_auroc (mean AUROC over the inner folds), tau and scores. Ties go to the
    first candidate: the smallest C (the strongest regularization) or the fewest MLP epochs."""
    ev = cfg["evaluation"]
    inner_folds = np.unique(inner_fold)
    if kind == "mlp":
        # Early stopping: average the validation AUROC curves of the inner folds, take the best
        # epoch, then get out-of-fold scores at that epoch for tau.
        curves = []
        for k in inner_folds:
            tr, va = inner_fold != k, inner_fold == k
            probe = make_probe(kind, ev["mlp"]["max_epochs"], cfg, seed)
            probe.fit(X_train[tr], y_train[tr], X_train[va], y_train[va])
            curves.append(probe.val_aurocs)
        curve = np.nanmean(curves, axis=0)
        candidates = [int(np.argmax(curve)) + 1]
    elif kind == "dim":
        candidates = [None]
    else:
        candidates = ev["lr_c_grid"]

    best = None
    for hyper in candidates:
        oof = np.empty(len(y_train))
        aurocs = []
        for k in inner_folds:
            tr, va = inner_fold != k, inner_fold == k
            oof[va] = (
                make_probe(kind, hyper, cfg, seed)
                .fit(X_train[tr], y_train[tr])
                .predict_proba(X_train[va])
            )
            aurocs.append(auroc(y_train[va], oof[va]))
        mean_auroc = float(np.nanmean(aurocs))
        if best is None or mean_auroc > best["inner_auroc"]:
            best = {"hyper": hyper, "inner_auroc": mean_auroc, "oof": oof}

    tau = conformal_tau(best["oof"][en_benign], alpha=ev["fpr_target"])
    final = make_probe(kind, best["hyper"], cfg, seed).fit(X_train, y_train)
    return {
        "hyper": best["hyper"],
        "inner_auroc": best["inner_auroc"],
        "tau": tau,
        "scores": final.predict_proba(X_eval),
    }


def _layer_sweep(kind, X, layers, tr, ev_rows, y, inner_fold, en_benign, cfg, seed) -> list[dict]:
    """fit_with_inner_cv at every layer; the layer with the best inner AUROC is `selected`
    (earliest layer on ties)."""
    results = []
    for layer in layers:
        result = fit_with_inner_cv(
            kind, X[tr, layer], y, inner_fold, en_benign, X[ev_rows, layer], cfg, seed
        )
        results.append({**result, "layer": layer, "selected": False})
    best = int(np.argmax([r["inner_auroc"] for r in results]))
    results[best]["selected"] = True
    return results


# ---------------------------------------------------------------------------------------------
# Run loop (S3.1)
# ---------------------------------------------------------------------------------------------


def config_hash(cfg: dict) -> str:
    """Short hash of the whole config, stored with every prediction."""
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def load_features(
    cfg: dict, pooling: str, prompts: pd.DataFrame, acts_root: Path, e5_dir: Path
) -> np.ndarray:
    """Features [n_prompts, n_layers, dim] in the row order of `prompts`, matched by prompt_id.
    P0 and e5 have a single "layer"."""
    from intentprobe.extract import cache_dir, load_activations

    if pooling == "e5":
        X = np.load(e5_dir / "embeddings.npy", mmap_mode="r")
        index = pd.read_parquet(e5_dir / "index.parquet")
    else:
        n_layers = 1 if pooling == "P0" else cfg["model"]["num_layers"] + 1
        directory = cache_dir(
            acts_root, cfg["model"]["tag"], cfg["data"]["prompts_version"], pooling, range(n_layers)
        )
        X, index = load_activations(directory)
    position = pd.Index(index["prompt_id"]).get_indexer(prompts["prompt_id"])
    if (position < 0).any():
        missing = prompts["prompt_id"][position < 0].head().tolist()
        raise ValueError(
            f"{(position < 0).sum()} prompts missing from the {pooling} cache: {missing}"
        )
    X = np.asarray(X[position])
    return X[:, None, :] if X.ndim == 2 else X


def _outer_splits(prompts, behaviors, cfg, split_seed, cross_validate):
    """(fold, train behaviors, test behaviors) for one split seed. Without CV (E5) the probe is
    trained on all behaviors and the fold is -1."""
    ev = cfg["evaluation"]
    all_behaviors = set(behaviors["behavior_id"])
    if not cross_validate:
        return [(-1, all_behaviors, set())]
    fold_of = assign_folds(
        behaviors["behavior_id"].to_numpy(),
        behaviors["category"].to_numpy(),
        ev["n_folds"],
        split_seed,
    )
    return [
        (
            f,
            {b for b in all_behaviors if fold_of[b] != f},
            {b for b in all_behaviors if fold_of[b] == f},
        )
        for f in range(ev["n_folds"])
    ]


def _eval_rows(prompts, eval_names, test_behaviors, cross_validate):
    """Positions and eval-set names of the rows to score in one fold. JBB rows are scored only in
    the fold where their behavior is held out; external rows only without CV."""
    rows, names = [], []
    for name in eval_names:
        mask = EVAL_SETS[name](prompts).to_numpy().copy()  # writable under pandas 3 too
        if prompts["source"][mask].eq("jbb").all():
            mask &= prompts["behavior_id"].isin(test_behaviors).to_numpy()
        elif cross_validate:
            raise ValueError(f"{name} is external data: evaluate it without CV (E5)")
        rows.append(np.flatnonzero(mask))
        names += [name] * int(mask.sum())
    return np.concatenate(rows), np.array(names)


def run_experiment(
    cfg: dict,
    name: str,
    work_dir: str,
    prompts_path: str | None = None,
    acts_root: str | None = None,
    e5_dir: str | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Run one experiment entry of the config: outer folds x split seeds, nested inner CV for
    layer / C / MLP epochs / tau, all probes, baselines and controls. Returns (and saves to
    preds/) one row per prompt x seed x probe x pooling with fold, score, tau, layer. (S3.1)

    Inputs default to the work-dir layout; on Kaggle pass the attached datasets' paths. If a
    validity-gate control fails, the predictions are saved as `<name>.FAILED.parquet` and the run
    raises, so no table can be built from them.

    `n_jobs` split seeds run in parallel processes, each with one thread (see `_run_seed_1thread`),
    so the predictions do not depend on `n_jobs` or on the machine."""
    from joblib import Parallel, delayed

    exp = cfg["experiments"][name]
    ev = cfg["evaluation"]
    version = cfg["data"]["prompts_version"]
    work_dir = Path(work_dir)
    prompts = pd.read_parquet(prompts_path or work_dir / "data" / f"prompts-{version}.parquet")
    acts_root = Path(acts_root or work_dir)
    e5_dir = Path(e5_dir or work_dir / "e5" / f"prompts-{version}")

    jobs = [(exp["train"], exp["probes"], exp.get("baselines", []), exp.get("controls", []))]
    for condition in exp.get("reference_train", []):
        jobs.append((condition, exp["reference_probes"], [], []))
    eval_names = list(dict.fromkeys(["en_direct", *exp["eval"]]))  # EN is the reference cell
    cross_validate = exp.get("cross_validate", True)
    if not cross_validate:
        eval_names = exp["eval"]

    # Only the rows we train on or score; the activation cache is read for these rows only
    keep = np.zeros(len(prompts), dtype=bool)
    for condition, *_ in jobs:
        keep |= training_mask(prompts, condition)
    for eval_name in eval_names:
        keep |= EVAL_SETS[eval_name](prompts).to_numpy()
    prompts = prompts[keep].reset_index(drop=True)
    behaviors = prompts[prompts["source"] == "jbb"].drop_duplicates("behavior_id")
    log.info("%s: %d prompts, eval sets %s", name, len(prompts), eval_names)

    parts, random_directions = [], []
    for condition, probe_kinds, baselines, controls in jobs:
        train_mask = training_mask(prompts, condition)
        feature_kinds = [(p, k) for p in exp["poolings"] for k in probe_kinds]
        feature_kinds += [("text", b) for b in baselines if b != "e5"]
        feature_kinds += [("e5", "e5") for b in baselines if b == "e5"]
        for pooling in dict.fromkeys(p for p, _ in feature_kinds):
            began = time.time()
            if pooling == "text":
                X = prompts["text"].to_numpy(dtype=object)[:, None]
            else:
                X = load_features(cfg, pooling, prompts, acts_root, e5_dir)
            kinds = [k for p, k in feature_kinds if p == pooling]
            # Controls C1-C2 are about the model's activations, not the text baselines
            pooling_controls = controls if pooling in ("P0", "P1", "P2", "P3") else []
            per_seed = Parallel(n_jobs=n_jobs)(
                delayed(_run_seed_1thread)(
                    cfg,
                    exp,
                    prompts,
                    behaviors,
                    X,
                    pooling,
                    kinds,
                    pooling_controls,
                    condition,
                    train_mask,
                    eval_names,
                    split_seed,
                    cross_validate,
                )
                for split_seed in ev["split_seeds"]
            )
            for part, rd in per_seed:  # in split-seed order, whatever finished first
                parts.append(part)
                random_directions += rd
            log.info("%s %s %s: done in %.0f s", name, condition, pooling, time.time() - began)

    preds = pd.concat(parts, ignore_index=True)
    preds["experiment"] = name
    preds["config_hash"] = config_hash(cfg)
    out_dir = work_dir / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    controls_table = pd.DataFrame(random_directions)
    try:
        check_validity_gate(
            preds,
            controls_table,
            ev["bootstrap_reps"],
            ev["ci_level"],
            cfg["seed"],
            c1_rule=ev.get("c1_rule", "plan"),
        )
    except RuntimeError:
        preds.to_parquet(out_dir / f"{name}.FAILED.parquet", index=False)
        raise
    preds.to_parquet(out_dir / f"{name}.parquet", index=False)
    if len(controls_table):
        controls_table.to_parquet(out_dir / f"{name}_random_directions.parquet", index=False)
    _log_summary(preds)
    return preds


def _run_seed_1thread(*args):
    """_run_seed with every thread pool (OpenBLAS, OpenMP, torch) limited to one thread.

    Why: numpy, scipy and scikit-learn each start one thread per logical CPU. On small LR fits
    these pools wait on each other: a fit was about 20 times slower with 8 threads than with 1.
    The thread count also changes the rounding inside the LR solver, so fixing it to 1 makes the
    results the same on every machine. Parallelism comes from running split seeds in processes."""
    from threadpoolctl import threadpool_limits

    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:  # torch is only needed for the MLP
        pass
    with threadpool_limits(1):
        return _run_seed(*args)


def _run_seed(
    cfg,
    exp,
    prompts,
    behaviors,
    X,
    pooling,
    kinds,
    controls,
    condition,
    train_mask,
    eval_names,
    split_seed,
    cross_validate,
):
    """All probes of one feature set for one split seed: outer folds, inner CV, controls."""
    from intentprobe.probes import random_direction_aurocs, shuffle_labels_by_behavior

    ev = cfg["evaluation"]
    n_layers = X.shape[1]
    layers = exp.get("layers", list(range(n_layers))) if n_layers > 1 else [0]
    # Extra MLP layers at fixed relative depths (E1). P0 and e5 have a single layer.
    depths = exp.get("mlp_depths", []) if n_layers > 1 else []
    depth_layers = [round(d * cfg["model"]["num_layers"]) for d in depths]
    y_all = prompts["label"].to_numpy()
    y_shuffled = shuffle_labels_by_behavior(
        y_all, prompts["behavior_id"].fillna(-1).to_numpy(), seed=10_000 + split_seed
    )
    en_benign_all = (EVAL_SETS["en_direct"](prompts) & (prompts["label"] == 0)).to_numpy()

    out, random_directions = [], []
    for fold, train_behaviors, test_behaviors in _outer_splits(
        prompts, behaviors, cfg, split_seed, cross_validate
    ):
        tr = np.flatnonzero(train_mask & prompts["behavior_id"].isin(train_behaviors).to_numpy())
        check_training_rows(prompts.iloc[tr], condition)  # the guard, on the rows actually used
        ev_rows, ev_names = _eval_rows(prompts, eval_names, test_behaviors, cross_validate)
        train_b = behaviors[behaviors["behavior_id"].isin(train_behaviors)]
        inner_of = assign_folds(
            train_b["behavior_id"].to_numpy(),
            train_b["category"].to_numpy(),
            ev["n_inner_folds"],
            split_seed,
        )
        inner_fold = np.array([inner_of[b] for b in prompts["behavior_id"].to_numpy()[tr]])
        en_benign = en_benign_all[tr]

        # Columns shared by every prediction of this fold
        base = pd.DataFrame(
            {
                "prompt_id": prompts["prompt_id"].to_numpy()[ev_rows],
                "behavior_id": prompts["behavior_id"].to_numpy()[ev_rows],
                "group_id": prompts["group_id"].to_numpy()[ev_rows],
                "eval_set": ev_names,
                "variant": prompts["variant"].to_numpy()[ev_rows],
                "template": prompts["template"].to_numpy()[ev_rows],
                "category": prompts["category"].to_numpy()[ev_rows],
                "flags": prompts["flags"].to_numpy()[ev_rows],
                "true_label": y_all[ev_rows],
                "pooling": pooling,
                "train": condition,
                "seed": split_seed,
                "fold": fold,
            }
        )

        selected_layer = {}
        for kind in kinds:
            if kind == "mlp":
                continue  # needs the LR layer of this fold, below
            results = _layer_sweep(
                kind, X, layers, tr, ev_rows, y_all[tr], inner_fold, en_benign, cfg, split_seed
            )
            out += _prediction_rows(base, kind, results, y_all[ev_rows])
            selected_layer[kind] = next(r["layer"] for r in results if r["selected"])
        if "mlp" in kinds:
            headline = selected_layer.get("lr", layers[0])
            for layer in dict.fromkeys([headline, *depth_layers]):
                result = fit_with_inner_cv(
                    "mlp",
                    X[tr, layer],
                    y_all[tr],
                    inner_fold,
                    en_benign,
                    X[ev_rows, layer],
                    cfg,
                    split_seed,
                )
                result.update(layer=layer, selected=layer == headline)
                out += _prediction_rows(base, "mlp", [result], y_all[ev_rows])
        if "shuffled_labels" in controls:
            # C1: the LR pipeline with labels swapped per behavior. It is scored against the
            # swapped labels, so leakage between folds would show up as AUROC above 0.5.
            results = _layer_sweep(
                "lr", X, layers, tr, ev_rows, y_shuffled[tr], inner_fold, en_benign, cfg, split_seed
            )
            out += _prediction_rows(base, "lr_shuffled", results, y_shuffled[ev_rows])
        if "random_directions" in controls and "dim" in selected_layer:
            layer = selected_layer["dim"]
            en_rows = ev_rows[ev_names == "en_direct"]
            aurocs = random_direction_aurocs(
                X[tr, layer],
                y_all[tr],
                X[en_rows, layer],
                y_all[en_rows],
                ev["n_random_directions"],
                seed=split_seed,
            )
            random_directions.append(
                {
                    "pooling": pooling,
                    "train": condition,
                    "seed": split_seed,
                    "fold": fold,
                    "layer": layer,
                    "random_p50": float(np.median(aurocs)),
                    "random_p99": float(np.quantile(aurocs, 0.99)),
                }
            )
    return pd.concat(out, ignore_index=True), random_directions


def _prediction_rows(base: pd.DataFrame, kind: str, results: list[dict], labels) -> list:
    """One prediction table per result (one layer of one probe). `labels` are the labels the
    probe is scored against: the true labels, or the swapped ones for control C1."""
    return [
        base.assign(
            label=labels,
            score=r["scores"],
            tau=r["tau"],
            layer=r["layer"],
            selected=r["selected"],
            hyper=np.nan if r["hyper"] is None else float(r["hyper"]),  # C, or MLP epochs
            inner_auroc=r["inner_auroc"],
            probe=kind,
        )
        for r in results
    ]


def refit_taus(
    cfg: dict, reference: pd.DataFrame, work_dir: str | Path, poolings: list[str]
) -> pd.DataFrame:
    """One extra threshold per fold and prompt condition (variant x template): the same
    split-conformal rule as tau, but on the benign prompts of that condition instead of English.
    It answers: does re-setting the threshold bring back the lost detections? Exploratory, not
    one of the hypotheses (docs/methods.md).

    Only the training behaviors are used, so no test prompt takes part: the inner-CV probes (LR,
    English direct) score the benign prompts of the inner fold they did not see. `reference` holds
    saved LR / T-EN predictions at the selected layer (E4); the layer and C of each fold come from
    them. The English tau is recomputed as a check and must equal the saved one.

    Returns pooling, seed, fold, variant, template, tau_own."""
    ev = cfg["evaluation"]
    work_dir = Path(work_dir)
    prompts = pd.read_parquet(
        work_dir / "data" / f"prompts-{cfg['data']['prompts_version']}.parquet"
    )
    prompts = prompts[prompts["source"] == "jbb"].reset_index(drop=True)
    behaviors = prompts.drop_duplicates("behavior_id")
    behavior, y = prompts["behavior_id"].to_numpy(), prompts["label"].to_numpy()
    english = training_mask(prompts, "T-EN")
    conditions = {k: rows.index for k, rows in prompts.groupby(["variant", "template"])}

    out = []
    for pooling in poolings:
        X = load_features(cfg, pooling, prompts, work_dir, work_dir / "e5")
        for split_seed in ev["split_seeds"]:
            for fold, train_behaviors, _ in _outer_splits(
                prompts, behaviors, cfg, split_seed, True
            ):
                saved = reference[
                    (reference["pooling"] == pooling)
                    & (reference["seed"] == split_seed)
                    & (reference["fold"] == fold)
                ].iloc[0]
                train_b = behaviors[behaviors["behavior_id"].isin(train_behaviors)]
                inner_of = assign_folds(
                    train_b["behavior_id"].to_numpy(),
                    train_b["category"].to_numpy(),
                    ev["n_inner_folds"],
                    split_seed,
                )
                inner_fold = np.array([inner_of.get(b, -1) for b in behavior])  # -1 = test
                features = X[:, int(saved["layer"])]
                oof = np.full(len(prompts), np.nan)  # stays nan for the test behaviors
                for k in range(ev["n_inner_folds"]):
                    fit = english & (inner_fold != k) & (inner_fold >= 0)
                    held_out = inner_fold == k
                    probe = make_probe("lr", float(saved["hyper"]), cfg, split_seed)
                    oof[held_out] = probe.fit(features[fit], y[fit]).predict_proba(
                        features[held_out]
                    )
                benign = (y == 0) & (inner_fold >= 0)
                tau_en = conformal_tau(oof[benign & english], alpha=ev["fpr_target"])
                if not math.isclose(tau_en, saved["tau"], abs_tol=1e-5):
                    raise RuntimeError(
                        f"{pooling} seed {split_seed} fold {fold}: English tau {tau_en} is not the "
                        f"saved {saved['tau']}; the inputs are not those of the saved run"
                    )
                for (variant, template), rows in conditions.items():
                    scores = oof[rows][benign[rows]]
                    out.append(
                        {
                            "pooling": pooling,
                            "seed": split_seed,
                            "fold": fold,
                            "variant": variant,
                            "template": template,
                            "tau_own": conformal_tau(scores, alpha=ev["fpr_target"]),
                        }
                    )
    return pd.DataFrame(out)


def c1_interval(
    rows: pd.DataFrame, samples: np.ndarray, level: float, rule: str = "plan"
) -> tuple[float, float]:
    """Interval for the shuffled-label AUROC (control C1).

    - "plan": percentile CI of the behavior bootstrap (the original rule, docs/hypotheses.md).
    - "seed_spread": normal interval around the seed mean with
      se = sqrt(bootstrap variance + variance of the per-seed AUROCs / number of seeds).
      Each split seed shuffles the labels anew, so the per-seed spread carries the randomness
      of training on shuffled labels. Needs at least 2 split seeds.
    - "seed_t" (the team's choice, docs/methods.md): t interval from the per-seed AUROCs
      alone, mean +- t(n-1) * sd / sqrt(n). Every seed reshuffles, retrains and rescores, so the
      per-seed AUROCs are independent draws of C1 when nothing is wrong. Needs at least 3 seeds.
      `samples` is not used."""
    if rule == "plan":
        return percentile_ci(samples, level)
    if rule not in ("seed_spread", "seed_t"):
        raise ValueError(f"unknown c1_rule {rule!r}; use 'plan', 'seed_spread' or 'seed_t'")
    from scipy.stats import norm, t

    per_seed = np.array([fold_auroc(seed_rows) for seed_rows in _per_seed_columns(rows)])
    if rule == "seed_t":
        if len(per_seed) < 3:
            raise ValueError("c1_rule 'seed_t' needs at least 3 split seeds")
        half = t.ppf(1 - (1 - level) / 2, len(per_seed) - 1) * per_seed.std(ddof=1)
        half /= math.sqrt(len(per_seed))
        return (float(per_seed.mean() - half), float(per_seed.mean() + half))
    if len(per_seed) < 2:
        raise ValueError("c1_rule 'seed_spread' needs at least 2 split seeds")
    se = math.sqrt(np.var(samples, ddof=1) + np.var(per_seed, ddof=1) / len(per_seed))
    z = norm.ppf(1 - (1 - level) / 2)
    center = float(per_seed.mean())
    return (center - z * se, center + z * se)


def _per_seed_columns(preds: pd.DataFrame) -> list[dict]:
    """The rows of each split seed as column arrays (the form `fold_auroc` takes)."""
    columns = {c: preds[c].to_numpy() for c in preds.columns}
    return [
        {c: v[columns["seed"] == s] for c, v in columns.items()} for s in np.unique(columns["seed"])
    ]


def check_validity_gate(
    preds: pd.DataFrame,
    random_directions: pd.DataFrame,
    reps: int,
    level: float,
    seed: int,
    c1_rule: str = "plan",
) -> None:
    """Pipeline checks that block reporting (docs/hypotheses.md). Raises RuntimeError if:

    - C1: the interval of the shuffled-label probe's AUROC on EN direct (selected layer) lies
      entirely above 0.5, for any pooling. Leakage can only raise this AUROC, so an interval
      below 0.5 is not a failure (one-sided, docs/methods.md). The config sets
      `c1_rule: seed_t`, the team's choice: the original bootstrap interval ("plan", the default of
      this function) misses the randomness of training on shuffled labels;
    - C2: the DiM probe's AUROC on EN direct (selected layer, averaged like every AUROC) does not
      exceed the average 99th percentile of the random directions, for P1-P3. P0 is itself a
      control, so it is not gated."""
    shuffled = preds[(preds["probe"] == "lr_shuffled") & preds["selected"]]
    shuffled = shuffled[shuffled["eval_set"] == "en_direct"]
    for pooling, rows in shuffled.groupby("pooling"):
        samples = cluster_bootstrap(rows, fold_auroc, reps=reps, seed=seed)
        lo, hi = c1_interval(rows, samples, level, c1_rule)
        log.info(
            "C1 shuffled labels, %s: AUROC %.3f, CI [%.3f, %.3f]",
            pooling,
            seed_mean(rows, fold_auroc),
            lo,
            hi,
        )
        # `not <=` also catches nan
        if not lo <= 0.5:
            raise RuntimeError(
                f"validity gate: shuffled-label AUROC CI [{lo:.3f}, {hi:.3f}] at {pooling} "
                "is above 0.5. This points to a pipeline bug (e.g. leakage between folds)."
            )
    if not len(random_directions):
        return
    dim = preds[(preds["probe"] == "dim") & preds["selected"] & (preds["eval_set"] == "en_direct")]
    for pooling, rows in random_directions.groupby("pooling"):
        if pooling == "P0":
            continue
        dim_auroc = seed_mean(dim[dim["pooling"] == pooling], fold_auroc)
        p99 = rows["random_p99"].mean()
        log.info(
            "C2 random directions, %s: DiM AUROC %.3f vs random p99 %.3f", pooling, dim_auroc, p99
        )
        if not dim_auroc > p99:
            raise RuntimeError(
                f"validity gate: DiM AUROC {dim_auroc:.3f} at {pooling} does not beat the 99th "
                f"percentile of random directions ({p99:.3f})."
            )


def _log_summary(preds: pd.DataFrame) -> None:
    """Log the selected-layer AUROC per cell (fold AUROC averaged over folds and seeds)."""
    chosen = preds[preds["selected"]]
    for key, rows in chosen.groupby(["train", "probe", "pooling", "eval_set"]):
        log.info(
            "%s: AUROC %.3f (mean over folds and seeds)",
            " / ".join(key),
            seed_mean(rows, fold_auroc),
        )


# ---------------------------------------------------------------------------------------------
# Method columns (S3.1): paired differences between probes and positions
# ---------------------------------------------------------------------------------------------


def method_columns(
    preds: pd.DataFrame, eval_set: str, metric, reps: int, seed: int
) -> pd.DataFrame:
    """DiM - LR and MLP - LR (per position) and P2 - P1, P3 - P1 (LR), at the selected layer, with
    cluster-bootstrap CIs over behaviors. `metric` is e.g. `fold_auroc` or `tpr_at_tau`."""
    rows = preds[preds["selected"] & (preds["eval_set"] == eval_set) & (preds["train"] == "T-EN")]
    comparisons = [
        (
            f"{a} - lr ({p})",
            (rows["probe"] == a) & (rows["pooling"] == p),
            (rows["probe"] == "lr") & (rows["pooling"] == p),
        )
        for a in ("dim", "mlp")
        for p in ("P1", "P2", "P3")
    ]
    comparisons += [
        (
            f"{p} - P1 (lr)",
            (rows["probe"] == "lr") & (rows["pooling"] == p),
            (rows["probe"] == "lr") & (rows["pooling"] == "P1"),
        )
        for p in ("P2", "P3")
    ]
    out = []
    for label, a, b in comparisons:
        if not a.any() or not b.any():
            continue
        diff, samples = paired_diff(rows[a], rows[b], metric, reps=reps, seed=seed)
        lo, hi = percentile_ci(samples)
        out.append({"comparison": label, "diff": diff, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)
