"""Splits, metrics, statistics and the cross-validated run loop (plan S0.4, S3.1)."""

import math

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

# ---------------------------------------------------------------------------------------------
# Behavior-grouped splits (ported, adapted to the plan)
# ---------------------------------------------------------------------------------------------


def assign_folds(behavior_ids: np.ndarray, categories: np.ndarray, n_folds: int, seed: int) -> dict:
    """Map each behavior to a fold, balanced by category.

    Within each category the behaviors are shuffled (rng seeded with `seed`) and dealt to folds
    round-robin, so with 10 behaviors per category and 5 folds every fold gets 2 per category
    (plan S3.1). Use it again on the training behaviors for the inner CV.

    Origin: both pilots split by behavior with sklearn's StratifiedGroupKFold
    (archive/notebook_jailbreak_defense.ipynb cell 30, archive/Assessment3.ipynb cell 34); this is the
    category-balanced version the plan specifies.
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

    Ported from `wilson` in archive/Assessment3.ipynb (cell 44).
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
# Run loop
# ---------------------------------------------------------------------------------------------


def run_experiment(cfg: dict, name: str, work_dir: str) -> pd.DataFrame:
    """Run one experiment entry of the config: outer folds x split seeds, nested inner CV for
    layer / C / MLP epochs / tau, all probes, baselines and controls. Returns (and saves to
    preds/) one row per prompt x seed x probe x pooling with fold, score, tau, layer. (S3.1)"""
    raise NotImplementedError("Plan step S3.1")
