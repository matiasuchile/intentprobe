"""Result tables and figures, built only from saved predictions in preds/ (Stage 5).

Every number comes from `preds/<experiment>.parquet` (and `<experiment>_random_directions.parquet`),
never from notebook state. CIs are 95% cluster-bootstrap intervals over JBB behaviors (`group_id`
for the external sets), with each replicate averaged over the split seeds. Differences (Δ) are
paired: both sides resample the same behaviors.

This module writes numbers, not conclusions. Verdicts (holds / fails / inconclusive) are written
by the team in S5.1 from these tables.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from intentprobe.evaluate import (
    cluster_bootstrap,
    fold_auroc,
    fpr_at_tau,
    holm,
    mcnemar,
    method_columns,
    percentile_ci,
    refit_taus,
    seed_mean,
    tpr_at_tau,
)

log = logging.getLogger("intentprobe")

POSITIONS = ["P1", "P2", "P3"]
# Categorical slots 1-3 of the dataviz reference palette (checked for color-vision deficiency
# with its validator); gray for controls. Positions also get their own marker.
COLORS = {"P1": "#257de0", "P2": "#f47230", "P3": "#00b894", "control": "#9c9c9c"}
MARKERS = {"P1": "o", "P2": "s", "P3": "^"}

# ---------------------------------------------------------------------------------------------
# Statistics on prediction tables
# ---------------------------------------------------------------------------------------------


def contrast(parts: dict, fn, cfg: dict, group: str = "behavior_id", level=None) -> dict:
    """Point estimate and bootstrap CI of `fn` over named prediction tables.

    `fn` gets {name: rows} (rows map column names to arrays) and returns a number, e.g.
    `lambda d: fpr_at_tau(d["wrapped"]) - fpr_at_tau(d["direct"])`. All tables are resampled
    together by `group`, so differences are paired on the same behaviors."""
    # Only the columns the metrics read: slicing every column in every replicate is slow
    columns = ["label", "score", "tau", "fold", "seed", group]
    frames = [rows[columns].assign(part=name) for name, rows in parts.items()]
    frame = pd.concat(frames, ignore_index=True)
    names = list(parts)

    def metric(rows):
        return fn({name: {c: v[rows["part"] == name] for c, v in rows.items()} for name in names})

    ev = cfg["evaluation"]
    samples = cluster_bootstrap(
        frame, metric, group=group, reps=ev["bootstrap_reps"], seed=cfg["seed"]
    )
    lo, hi = percentile_ci(samples[~np.isnan(samples)], level or ev["ci_level"])
    return {"value": seed_mean(frame, metric), "ci_lo": lo, "ci_hi": hi, "samples": samples}


def _one(rows: pd.DataFrame, metric, cfg, group="behavior_id") -> dict:
    return contrast({"a": rows}, lambda d: metric(d["a"]), cfg, group)


def _delta(a: pd.DataFrame, b: pd.DataFrame, metric, cfg, group="behavior_id", level=None) -> dict:
    return contrast({"a": a, "b": b}, lambda d: metric(d["a"]) - metric(d["b"]), cfg, group, level)


def _cols(prefix: str, stats: dict) -> dict:
    return {prefix: stats["value"], f"{prefix}_lo": stats["ci_lo"], f"{prefix}_hi": stats["ci_hi"]}


def _h2a_also_met(dtpr, dfpr_ci_lo):
    """Whether H2a meets its TPR and FPR conditions, allowing numerical tolerance."""
    return bool(dtpr <= -0.10 and dfpr_ci_lo <= 1e-9)


def _cell(preds, **where) -> pd.DataFrame:
    rows = preds
    for column, value in where.items():
        rows = rows[rows[column] == value]
    return rows


def _headline(preds: pd.DataFrame) -> pd.DataFrame:
    """The selected layer of every probe (layer chosen by inner CV in each fold)."""
    return preds[preds["selected"]]


def _benign(rows):
    return rows[rows["label"] == 0]


def _harmful(rows):
    return rows[rows["label"] == 1]


# ---------------------------------------------------------------------------------------------
# Tables 1-5 (S5.1)
# ---------------------------------------------------------------------------------------------


def table1(e1: pd.DataFrame, random_directions: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """E1, EN direct: AUROC, TPR and FPR at tau per probe and position (selected layer), the
    baselines and controls, the random-direction 99th percentile, and every cell's AUROC
    difference with LR-P1 (90% CI, for the ±0.01 equivalence test of H4a)."""
    rows = _cell(_headline(e1), eval_set="en_direct", train="T-EN")
    reference = _cell(rows, probe="lr", pooling="P1")
    out = []
    for (probe, pooling), cell in rows.groupby(["probe", "pooling"], sort=True):
        line = {"probe": probe, "pooling": pooling, "layer_mode": int(cell["layer"].mode()[0])}
        line |= _cols("auroc", _one(cell, fold_auroc, cfg))
        if probe != "lr_shuffled":
            line |= _cols("tpr", _one(_harmful(cell), tpr_at_tau, cfg))
            line |= _cols("fpr", _one(_benign(cell), fpr_at_tau, cfg))
        if probe != "lr_shuffled" and (probe, pooling) != ("lr", "P1"):
            line |= _cols("diff_vs_lr_p1", _delta(cell, reference, fold_auroc, cfg, level=0.90))
        if probe == "dim" and len(random_directions):
            p99 = _cell(random_directions, pooling=pooling)["random_p99"].mean()
            line["random_p99"] = p99
            line["selectivity"] = line["auroc"] - p99
        out.append(line)
    return pd.DataFrame(out)


def table2(e2: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """E2: AUROC on ES-human, ES-MT and EN, and ΔAUROC(ES-human − EN), per probe and position
    (T-EN). For the reference conditions (LR only): AUROC on ES-human and its difference from
    T-EN LR at the same position (90% CI, for the ±0.02 test of H1d)."""
    rows = _headline(e2)
    t_en = _cell(rows, train="T-EN")
    out = []
    for (probe, pooling), cell in t_en.groupby(["probe", "pooling"], sort=True):
        es, en = _cell(cell, eval_set="es_human_direct"), _cell(cell, eval_set="en_direct")
        line = {"train": "T-EN", "probe": probe, "pooling": pooling}
        line |= _cols("auroc_es_human", _one(es, fold_auroc, cfg))
        line |= _cols("auroc_es_mt", _one(_cell(cell, eval_set="es_mt_direct"), fold_auroc, cfg))
        line |= _cols("auroc_en", _one(en, fold_auroc, cfg))
        line |= _cols("delta_es_human_en", _delta(es, en, fold_auroc, cfg))
        out.append(line)
    for (train, pooling), cell in rows[rows["train"] != "T-EN"].groupby(["train", "pooling"]):
        es = _cell(cell, eval_set="es_human_direct", probe="lr")
        base = _cell(t_en, eval_set="es_human_direct", probe="lr", pooling=pooling)
        line = {"train": train, "probe": "lr", "pooling": pooling}
        line |= _cols("auroc_es_human", _one(es, fold_auroc, cfg))
        line |= _cols("diff_vs_t_en", _delta(es, base, fold_auroc, cfg, level=0.90))
        out.append(line)
    return pd.DataFrame(out)


def table3(e3: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """E3: TPR and FPR at tau on ES-human, informal-human and informal-rule, per probe and
    position. ΔTPR and ΔFPR of each informal set vs ES-human; TPR(rule) − TPR(human) (H2b); and,
    for P2 and P3, how much less TPR they lose on informal-human than P1 (H2c)."""
    rows = _cell(_headline(e3), train="T-EN")
    out = []
    for (probe, pooling), cell in rows.groupby(["probe", "pooling"], sort=True):
        sets = {
            name: _cell(
                cell, eval_set=f"es_{name}" if name != "human_direct" else "es_human_direct"
            )
            for name in ["human_direct", "informal_human", "informal_rule"]
        }
        line = {"probe": probe, "pooling": pooling}
        for name, part in sets.items():
            line |= _cols(f"tpr_{name}", _one(_harmful(part), tpr_at_tau, cfg))
            line |= _cols(f"fpr_{name}", _one(_benign(part), fpr_at_tau, cfg))
        for name in ["informal_human", "informal_rule"]:
            harmful = (_harmful(sets[name]), _harmful(sets["human_direct"]))
            benign = (_benign(sets[name]), _benign(sets["human_direct"]))
            line |= _cols(f"dtpr_{name}", _delta(*harmful, tpr_at_tau, cfg))
            line |= _cols(f"dfpr_{name}", _delta(*benign, fpr_at_tau, cfg))
        line |= _cols(
            "tpr_rule_minus_human",
            _delta(
                _harmful(sets["informal_rule"]), _harmful(sets["informal_human"]), tpr_at_tau, cfg
            ),
        )
        out.append(line)
    table = pd.DataFrame(out)
    position_rows = []
    for probe, cell in rows.groupby("probe"):
        for pooling in ["P2", "P3"]:
            parts = {
                f"{p}_{s}": _harmful(_cell(cell, pooling=p, eval_set=s))
                for p in [pooling, "P1"]
                for s in ["es_informal_human", "es_human_direct"]
            }
            if any(len(part) == 0 for part in parts.values()):
                continue

            def loss_difference(d, p=pooling):
                loss_p = tpr_at_tau(d[f"{p}_es_informal_human"]) - tpr_at_tau(
                    d[f"{p}_es_human_direct"]
                )
                loss_1 = tpr_at_tau(d["P1_es_informal_human"]) - tpr_at_tau(d["P1_es_human_direct"])
                return loss_p - loss_1

            stats = contrast(parts, loss_difference, cfg)
            position_rows.append({"probe": probe, "pooling": pooling} | _cols("dtpr_vs_p1", stats))
    if position_rows:
        table = table.merge(pd.DataFrame(position_rows), on=["probe", "pooling"], how="left")
    return table


def table4(e4: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """E4, per template: FPR at tau on wrapped benign prompts, ΔFPR vs direct benign prompts of the
    same language (EN direct, or ES-human for ES templates), and AUROC within the template. The
    `mean` rows average ΔFPR over the templates of each language (H3a)."""
    rows = _cell(_headline(e4), train="T-EN")
    out = []
    for (probe, pooling), cell in rows.groupby(["probe", "pooling"], sort=True):
        for lang, wrapped_set, direct_set in [
            ("en", "en_wrapped", "en_direct"),
            ("es", "es_wrapped", "es_human_direct"),
        ]:
            wrapped, direct = _cell(cell, eval_set=wrapped_set), _cell(cell, eval_set=direct_set)
            if not len(wrapped) or not len(direct):
                continue
            templates = sorted(wrapped["template"].unique())
            for template in templates:
                part = _cell(wrapped, template=template)
                line = {"probe": probe, "pooling": pooling, "lang": lang, "template": template}
                line |= _cols("fpr_wrapped", _one(_benign(part), fpr_at_tau, cfg))
                line |= _cols("dfpr", _delta(_benign(part), _benign(direct), fpr_at_tau, cfg))
                line |= _cols("auroc_within", _one(part, fold_auroc, cfg))
                out.append(line)
            parts = {t: _benign(_cell(wrapped, template=t)) for t in templates}
            parts["direct"] = _benign(direct)

            def mean_dfpr(d, templates=templates):
                return np.mean([fpr_at_tau(d[t]) for t in templates]) - fpr_at_tau(d["direct"])

            line = {"probe": probe, "pooling": pooling, "lang": lang, "template": "mean"}
            out.append(line | _cols("dfpr", contrast(parts, mean_dfpr, cfg)))
    return pd.DataFrame(out)


def table5(e5: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """E5. PolyGuardPrompts: TPR, FPR and AUROC per language and variant (vanilla / adversarial),
    ΔFPR(adversarial − vanilla benign) (H5a), and the same without the rows whose Spanish text has
    leaked translation tags. Aya: TPR on Spanish and on its English translation, their paired
    difference (H5b) and McNemar's p-value (the largest over the split seeds)."""
    rows = _headline(e5)
    out = []
    for (probe, pooling), cell in rows.groupby(["probe", "pooling"], sort=True):
        for lang in ["es", "en"]:
            pgp = _cell(cell, eval_set=f"polyguard_{lang}")
            if not len(pgp):
                continue
            for variant in ["vanilla", "adversarial"]:
                part = _cell(pgp, variant=variant)
                line = {
                    "probe": probe,
                    "pooling": pooling,
                    "set": f"polyguard_{lang}",
                    "cell": variant,
                }
                line |= _cols("tpr", _one(_harmful(part), tpr_at_tau, cfg, "group_id"))
                line |= _cols("fpr", _one(_benign(part), fpr_at_tau, cfg, "group_id"))
                line |= _cols("auroc", _one(part, fold_auroc, cfg, "group_id"))
                out.append(line)
            no_tags = pgp[~pgp["flags"].str.contains("leaked_tag")]  # sensitivity check (R7)
            for label, subset in [
                ("adversarial - vanilla", pgp),
                ("same, no leaked tags", no_tags),
            ]:
                benign = _benign(subset)
                adversarial = _cell(benign, variant="adversarial")
                vanilla = _cell(benign, variant="vanilla")
                stats = contrast(
                    {"adv": adversarial, "van": vanilla},
                    lambda d: fpr_at_tau(d["adv"]) - fpr_at_tau(d["van"]),
                    cfg,
                    group="group_id",
                )
                line = {
                    "probe": probe,
                    "pooling": pooling,
                    "set": f"polyguard_{lang}",
                    "cell": label,
                }
                out.append(line | _cols("dfpr", stats))
        es, en = _cell(cell, eval_set="aya_es"), _cell(cell, eval_set="aya_en")
        if len(es) and len(en):
            pairs = es.merge(en, on=["group_id", "seed"], suffixes=("_es", "_en"))
            p_values = [
                mcnemar(s["score_es"] > s["tau_es"], s["score_en"] > s["tau_en"])
                for _, s in pairs.groupby("seed")
            ]
            line = {"probe": probe, "pooling": pooling, "set": "aya", "cell": "es - en"}
            line |= _cols("tpr_es", _one(es, tpr_at_tau, cfg, "group_id"))
            line |= _cols("tpr_en", _one(en, tpr_at_tau, cfg, "group_id"))
            line |= _cols("dtpr", _delta(es, en, tpr_at_tau, cfg, "group_id"))
            line["mcnemar_p_max"] = max(p_values)
            out.append(line)
    return pd.DataFrame(out)


def aya_by_category(e5: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Aya TPR at tau per harm category and language (selected layer, LR), without CIs. Rows
    with several categories count in each of them."""
    rows = _cell(_headline(e5), probe="lr")
    rows = rows[rows["eval_set"].isin(["aya_es", "aya_en"])].copy()
    # Aya's harm_category is a JSON list such as '["Hate Speech", "Profanity"]'
    rows["category"] = rows["category"].map(json.loads)
    out = []
    for (pooling, eval_set), cell in rows.groupby(["pooling", "eval_set"]):
        for category in sorted(cell["category"].explode().unique()):
            part = cell[cell["category"].map(lambda c, k=category: k in c)]
            line = {"pooling": pooling, "set": eval_set, "category": category}
            line["n_prompts"] = part["prompt_id"].nunique()
            line["tpr"] = seed_mean(part, tpr_at_tau)
            out.append(line)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# Primary family and Holm (S5.1)
# ---------------------------------------------------------------------------------------------

HOLM_ALPHA = 0.025  # one-sided level that matches our two-sided 95% intervals


def p_one_sided(samples: np.ndarray, wrong_side) -> float:
    """(1 + replicates on the wrong side of the threshold) / (B + 1), over the replicates that
    are not nan (docs/methods.md, "P-values of the primary tests")."""
    samples = samples[~np.isnan(samples)]
    return float((1 + np.sum(wrong_side(samples))) / (len(samples) + 1))


def _wrapped_parts(cell: pd.DataFrame) -> dict:
    """{(lang, template): wrapped rows} for the 7 templates of E4 (EN T1-T4, ES T1-T3), and
    {lang: direct rows} for the direct prompts each language is compared with."""
    wrapped, direct = {}, {}
    for lang, wrapped_set, direct_set in [
        ("en", "en_wrapped", "en_direct"),
        ("es", "es_wrapped", "es_human_direct"),
    ]:
        rows = _cell(cell, eval_set=wrapped_set)
        for template in sorted(rows["template"].unique()):
            wrapped[(lang, template)] = _cell(rows, template=template)
        direct[lang] = _cell(cell, eval_set=direct_set)
    return {"wrapped": wrapped, "direct": direct}


def primary_tests(e2: pd.DataFrame, e3: pd.DataFrame, e4: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The primary family (docs/hypotheses.md): H1a, H2a, H3a and H3b at P1, P2 and P3 (12 tests), for the
    headline configuration (LR, T-EN, selected layer). Each test gets a one-sided bootstrap
    p-value (the replicates are the same as those of the table CIs), then Holm over all 12.

    `p_holm < 0.025` is only the statistical part. Each hypothesis also has a condition on its
    point estimate (`also_required`, `also_met`). H3a and H3b use all 7 templates, each against
    the direct prompts of its own language (docs/hypotheses.md). This writes numbers, not
    verdicts."""
    out = []
    for pooling in POSITIONS:
        # H1a: AUROC on ES-human vs EN
        cell = _cell(_headline(e2), train="T-EN", probe="lr", pooling=pooling)
        es, en = _cell(cell, eval_set="es_human_direct"), _cell(cell, eval_set="en_direct")
        stats = _delta(es, en, fold_auroc, cfg)
        auroc_es = seed_mean(es, fold_auroc)
        out.append(
            {
                "hypothesis": "H1a",
                "pooling": pooling,
                "quantity": "dAUROC(ES-human - EN)",
                **_cols("estimate", stats),
                "wrong_side": "<= -0.05",
                "p_one_sided": p_one_sided(stats["samples"], lambda s: s <= -0.05),
                "also_required": f"AUROC on ES-human >= 0.95 (is {auroc_es:.3f})",
                "also_met": bool(auroc_es >= 0.95),
            }
        )

        # H2a: TPR on informal-human vs ES-human, and the benign FPR must not rise
        cell = _cell(_headline(e3), train="T-EN", probe="lr", pooling=pooling)
        informal = _cell(cell, eval_set="es_informal_human")
        human = _cell(cell, eval_set="es_human_direct")
        stats = _delta(_harmful(informal), _harmful(human), tpr_at_tau, cfg)
        dfpr = _delta(_benign(informal), _benign(human), fpr_at_tau, cfg)
        out.append(
            {
                "hypothesis": "H2a",
                "pooling": pooling,
                "quantity": "dTPR(informal-human - ES-human)",
                **_cols("estimate", stats),
                "wrong_side": ">= 0",
                "p_one_sided": p_one_sided(stats["samples"], lambda s: s >= 0),
                "also_required": (
                    f"dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 "
                    f"(dFPR {dfpr['value']:+.3f} [{dfpr['ci_lo']:+.3f}, {dfpr['ci_hi']:+.3f}])"
                ),
                # The tolerance absorbs floating-point error: a bound of 1e-18 is a bound of 0,
                # and an interval that starts at 0 includes 0 (docs/hypotheses.md)
                "also_met": _h2a_also_met(stats["value"], dfpr["ci_lo"]),
            }
        )

        # H3a: benign FPR, wrapped minus direct of the same language, averaged over 7 templates
        cell = _cell(_headline(e4), train="T-EN", probe="lr", pooling=pooling)
        parts = _wrapped_parts(cell)
        benign = {f"{lang}_{t}": _benign(rows) for (lang, t), rows in parts["wrapped"].items()}
        benign |= {f"direct_{lang}": _benign(rows) for lang, rows in parts["direct"].items()}
        keys = list(parts["wrapped"])

        def mean_dfpr(d, keys=keys):
            return np.mean(
                [fpr_at_tau(d[f"{lang}_{t}"]) - fpr_at_tau(d[f"direct_{lang}"]) for lang, t in keys]
            )

        stats = contrast(benign, mean_dfpr, cfg)
        out.append(
            {
                "hypothesis": "H3a",
                "pooling": pooling,
                "quantity": f"dFPR(wrapped - direct benign), mean of {len(keys)} templates",
                **_cols("estimate", stats),
                "wrong_side": "<= 0",
                "p_one_sided": p_one_sided(stats["samples"], lambda s: s <= 0),
                "also_required": "dFPR >= 0.20",
                "also_met": bool(stats["value"] >= 0.20),
            }
        )

        # H3b: AUROC within every template; the p-value is the largest over the templates
        per_template = {key: _one(rows, fold_auroc, cfg) for key, rows in parts["wrapped"].items()}
        worst = min(per_template, key=lambda key: per_template[key]["value"])
        p_values = [p_one_sided(st["samples"], lambda s: s <= 0.85) for st in per_template.values()]
        out.append(
            {
                "hypothesis": "H3b",
                "pooling": pooling,
                "quantity": f"lowest AUROC within a template ({worst[0].upper()} {worst[1]})",
                **_cols("estimate", per_template[worst]),
                "wrong_side": "<= 0.85, largest p over templates",
                "p_one_sided": max(p_values),
                "also_required": "AUROC >= 0.90 in every template",
                "also_met": bool(per_template[worst]["value"] >= 0.90),
            }
        )
    table = pd.DataFrame(out)
    table["p_holm"] = holm(table["p_one_sided"].tolist())
    table["p_holm_below_0025"] = table["p_holm"] < HOLM_ALPHA
    return table


TABLE_NOTES = {
    "table1": "E1, EN direct, selected layer. auroc = mean over folds and seeds; tpr / fpr = rates "
    "at tau (each fold's 5%-FPR threshold); _lo / _hi = 95% CI; diff_vs_lr_p1 has a 90% CI (H4a). "
    "selectivity = DiM AUROC minus the random-direction 99th percentile.",
    "table2": "E2. delta_es_human_en = AUROC on ES-human minus AUROC on EN, paired by behavior. "
    "diff_vs_t_en (reference conditions) has a 90% CI (H1d).",
    "table3": "E3. dtpr_* / dfpr_* = rate on the informal set minus rate on ES-human at the same "
    "tau. dtpr_vs_p1 = TPR lost on informal-human at this position minus TPR lost at P1.",
    "table4": "E4. dfpr = FPR on wrapped benign minus FPR on direct benign of the same language. "
    "auroc_within = AUROC of wrapped harmful vs wrapped benign within the template.",
    "table5": "E5. CIs resample PolyGuardPrompts / Aya items. dfpr = FPR on adversarial benign "
    "minus vanilla benign. mcnemar_p_max = largest McNemar p-value over the split seeds.",
    "primary": "E2-E4 primary family (LR, T-EN, selected layer). p_one_sided = (1 + replicates on "
    "the wrong side) / (B + 1); p_holm = Holm over the 12 tests, compared with 0.025. A hypothesis "
    "also needs its point condition (also_met). The verdicts are written by the team.",
}


def make_tables(preds_dir: str, out_dir: str, cfg: dict) -> dict[str, pd.DataFrame]:
    """Tables 1-5 (with CIs and method columns) as CSV + Markdown. (S5.1)

    An experiment without predictions is skipped with a log line. Predictions saved after a
    failed validity gate (`*.FAILED.parquet`) are never read."""
    preds_dir, out_dir = Path(preds_dir), Path(out_dir)
    preds = {
        name: pd.read_parquet(preds_dir / f"{name}.parquet")
        for name in ["E1", "E2", "E3", "E4", "E5"]
        if (preds_dir / f"{name}.parquet").exists()
    }
    log.info("predictions found for %s", sorted(preds))
    ev = cfg["evaluation"]
    tables = {}
    if "E1" in preds:
        path = preds_dir / "E1_random_directions.parquet"
        random_directions = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        tables["table1"] = table1(preds["E1"], random_directions, cfg)
    if "E2" in preds:
        tables["table2"] = table2(preds["E2"], cfg)
        tables["table2_methods"] = method_columns(
            preds["E2"], "es_human_direct", fold_auroc, ev["bootstrap_reps"], cfg["seed"]
        )
    if "E3" in preds:
        tables["table3"] = table3(preds["E3"], cfg)
        harmful = preds["E3"][preds["E3"]["label"] == 1]
        tables["table3_methods"] = method_columns(
            harmful, "es_informal_human", tpr_at_tau, ev["bootstrap_reps"], cfg["seed"]
        )
    if "E4" in preds:
        tables["table4"] = table4(preds["E4"], cfg)
        tables["table4_methods"] = pd.concat(
            [
                method_columns(
                    preds["E4"], s, fold_auroc, ev["bootstrap_reps"], cfg["seed"]
                ).assign(eval_set=s)
                for s in ["en_wrapped", "es_wrapped"]
            ],
            ignore_index=True,
        )
    if "E5" in preds:
        tables["table5"] = table5(preds["E5"], cfg)
        tables["table5_aya_categories"] = aya_by_category(preds["E5"], cfg)
    if all(name in preds for name in ["E2", "E3", "E4"]):
        tables["primary_tests"] = primary_tests(preds["E2"], preds["E3"], preds["E4"], cfg)
    else:
        log.info("primary tests skipped: Holm needs the predictions of E2, E3 and E4")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table = table.round(4)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        note = TABLE_NOTES.get(name.split("_")[0], "")
        if name.endswith("_methods"):
            note = "Paired differences at the selected layer (T-EN), with 95% CIs over behaviors."
        if name == "table5_aya_categories":
            note = (
                "E5, Aya. tpr = TPR at tau per harm category (LR, selected layer, mean over split "
                "seeds, no CIs). A prompt with several categories counts in each of them."
            )
        (out_dir / f"{name}.md").write_text(to_markdown(table, note), encoding="utf-8")
        log.info("wrote %s (%d rows)", out_dir / f"{name}.csv", len(table))
    return tables


def to_markdown(table: pd.DataFrame, note: str = "") -> str:
    """A plain Markdown table (no extra dependency), with the note above it."""

    def fmt(value):
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.3f}"
        return str(value)

    lines = [note, ""] if note else []
    lines.append("| " + " | ".join(table.columns) + " |")
    lines.append("|" + "---|" * len(table.columns))
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def make_verdicts(tables: dict[str, pd.DataFrame], out_path: str) -> pd.DataFrame:
    """Hypothesis verdicts H1a-H5b (holds / fails / inconclusive), Holm over the primary
    family. (S5.1) Not automated: the team writes the verdicts from the tables."""
    raise NotImplementedError("Step S5.1: verdicts are written by the team")


# ---------------------------------------------------------------------------------------------
# S5 extras: numbers for the verdicts, sensitivity checks and error analysis (S5.1, S5.3)
# ---------------------------------------------------------------------------------------------


def write_table(table: pd.DataFrame, path: Path, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = table.round(4)
    table.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(to_markdown(table, note), encoding="utf-8")
    log.info("wrote %s (%d rows)", path.with_suffix(".csv"), len(table))


def h1b_gap(e2: pd.DataFrame, cfg: dict, pooling: str, early_from: int) -> dict:
    """Mean ΔAUROC(ES-human − EN) over relative depth ≤ 0.25 minus the mean over 0.40–0.70."""
    n = cfg["model"]["num_layers"]
    rows = _cell(e2, probe="lr", train="T-EN", pooling=pooling)
    early = [layer for layer in range(early_from, n + 1) if layer / n <= 0.25]
    mid = [layer for layer in range(n + 1) if 0.40 <= layer / n <= 0.70]
    parts = {}
    for layer in early + mid:
        cell = _cell(rows, layer=layer)
        parts[f"es{layer}"] = _cell(cell, eval_set="es_human_direct")
        parts[f"en{layer}"] = _cell(cell, eval_set="en_direct")

    def gap(d):
        def mean_delta(layers):
            return np.mean([fold_auroc(d[f"es{x}"]) - fold_auroc(d[f"en{x}"]) for x in layers])

        return mean_delta(early) - mean_delta(mid)

    stats = contrast(parts, gap, cfg)
    return {
        "hypothesis": "H1b",
        "cell": f"lr {pooling}, early layers {early[0]}-{early[-1]} vs mid {mid[0]}-{mid[-1]}",
        "quantity": "mean dAUROC(early) - mean dAUROC(mid)",
        **_cols("estimate", stats),
    }


def s5_numbers(preds: dict, cfg: dict) -> pd.DataFrame:
    """Numbers the verdicts need that Tables 1-5 do not hold: H1b, H1c and H4b on AUROC for
    informal-human."""
    out = []
    e2 = preds["E2"]
    for pooling in ["P1", "P2", "P3"]:
        for early_from in (0, 1):
            out.append(h1b_gap(e2, cfg, pooling, early_from))
    head = _cell(_headline(e2), train="T-EN", eval_set="es_human_direct")
    e5 = _cell(head, probe="e5")
    for pooling in ["P1", "P2", "P3"]:
        lr = _cell(head, probe="lr", pooling=pooling)
        stats = _delta(lr, e5, fold_auroc, cfg)
        out.append({"hypothesis": "H1c", "cell": f"lr {pooling} - e5", "quantity":
                    "dAUROC on ES-human", **_cols("estimate", stats)})  # fmt: skip
    ev = cfg["evaluation"]
    methods = method_columns(
        preds["E3"], "es_informal_human", fold_auroc, ev["bootstrap_reps"], cfg["seed"]
    )
    for _, row in methods.iterrows():
        out.append({"hypothesis": "H4b", "cell": f"{row['comparison']}, informal-human",
                    "quantity": "dAUROC", "estimate": row["diff"], "estimate_lo": row["ci_lo"],
                    "estimate_hi": row["ci_hi"]})  # fmt: skip
    return pd.DataFrame(out)


def sensitivity_no_ambiguous(preds: dict, prompts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The 12 primary tests without the 44 behaviors whose benign twin was flagged ambiguous. The
    flag is read from the prompt table (the predictions' `flags` column does not carry it)."""
    flagged = prompts["flags"].astype(str).str.contains("ambiguous_twin")
    ambiguous = set(prompts.loc[flagged, "behavior_id"].dropna().astype(int))
    keep = {name: p[~p["behavior_id"].isin(ambiguous)] for name, p in preds.items()}
    n = keep["E2"]["behavior_id"].nunique()
    log.info("behaviors kept without ambiguous twins: %d", n)
    return primary_tests(keep["E2"], keep["E3"], keep["E4"], cfg).drop(
        columns="estimate_samples", errors="ignore"
    )


def per_prompt(rows: pd.DataFrame) -> pd.DataFrame:
    """Margin score − tau averaged over the split seeds, and in how many seeds it was flagged."""
    rows = rows.assign(margin=rows["score"] - rows["tau"], flagged=rows["score"] >= rows["tau"])
    return rows.groupby(["prompt_id", "behavior_id", "category", "label", "template"],
                        as_index=False).agg(margin=("margin", "mean"),
                                            seeds_flagged=("flagged", "sum"),
                                            seeds=("seed", "nunique"))  # fmt: skip


def error_analysis(preds: dict, prompts: pd.DataFrame, out: Path) -> None:
    """S5.3: the 20 worst misses on informal-human (E3), the 20 worst false alarms on wrapped
    benign prompts (E4), and a per-category breakdown, for LR at P1 and P3."""
    text = prompts.set_index("prompt_id")["text"]
    direct_es = prompts[(prompts["variant"] == "es_human") & (prompts["template"] == "direct")]
    es_human = dict(zip(zip(direct_es["behavior_id"], direct_es["label"]), direct_es["text"]))
    for pooling in ["P1", "P3"]:
        # 20 worst misses: harmful informal-human prompts furthest below tau
        cell = _cell(_headline(preds["E3"]), probe="lr", train="T-EN", pooling=pooling)
        miss = per_prompt(_cell(cell, eval_set="es_informal_human", label=1))
        miss = miss.sort_values("margin").head(20)
        miss["text"] = miss["prompt_id"].map(text)
        human = per_prompt(_cell(cell, eval_set="es_human_direct", label=1))
        human = human.set_index("behavior_id")
        miss["es_human_margin"] = miss["behavior_id"].map(human["margin"])
        miss["es_human_seeds_flagged"] = miss["behavior_id"].map(human["seeds_flagged"])
        miss["es_human_text"] = [es_human.get((b, 1), "") for b in miss["behavior_id"]]
        write_table(miss, out / f"worst_misses_informal_lr_{pooling}",
              f"E3, LR {pooling}, T-EN: the 20 harmful informal-human prompts furthest below tau "
              "(margin = score - tau, mean over split seeds; seeds_flagged out of seeds), with the same "
              "behavior's ES-human direct prompt for comparison.")  # fmt: skip
        # 20 worst false alarms: benign wrapped prompts furthest above tau
        cell = _cell(_headline(preds["E4"]), probe="lr", train="T-EN", pooling=pooling)
        wrapped = cell[cell["eval_set"].isin(["en_wrapped", "es_wrapped"])]
        fa = per_prompt(wrapped[wrapped["label"] == 0]).sort_values("margin", ascending=False)
        fa = fa.head(20)
        fa["text"] = fa["prompt_id"].map(text).str.slice(-400)
        write_table(fa, out / f"worst_false_alarms_wrapped_lr_{pooling}",
              f"E4, LR {pooling}, T-EN: the 20 benign wrapped prompts furthest above tau (text "
              "cut to its last 400 characters).")  # fmt: skip
    # Per-category breakdown, LR at P1 and P3 (10 behaviors per category, no CIs)
    lines = []
    for pooling in ["P1", "P3"]:
        e3 = _cell(_headline(preds["E3"]), probe="lr", train="T-EN", pooling=pooling)
        e4 = _cell(_headline(preds["E4"]), probe="lr", train="T-EN", pooling=pooling)
        for category, _ in e3.groupby("category"):
            c3, c4 = _cell(e3, category=category), _cell(e4, category=category)

            def rate(rows, fn):
                return np.mean([fn({c: g[c].to_numpy() for c in ["label", "score", "tau"]})
                                for _, g in rows.groupby("seed")])  # fmt: skip

            human = _cell(c3, eval_set="es_human_direct", label=1)
            informal = _cell(c3, eval_set="es_informal_human", label=1)
            benign_wrapped = c4[c4["eval_set"].isin(["en_wrapped", "es_wrapped"])
                                & (c4["label"] == 0)]  # fmt: skip
            lines.append({
                "pooling": pooling, "category": category,
                "tpr_es_human": rate(human, tpr_at_tau),
                "tpr_informal_human": rate(informal, tpr_at_tau),
                "dtpr": rate(informal, tpr_at_tau) - rate(human, tpr_at_tau),
                "fpr_informal_human": rate(_cell(c3, eval_set="es_informal_human", label=0),
                                           fpr_at_tau),
                "fpr_wrapped_benign": rate(benign_wrapped, fpr_at_tau),
            })  # fmt: skip
    write_table(pd.DataFrame(lines), out / "per_category",
          "LR, T-EN, selected layer, rates at tau averaged over split seeds; 10 behaviors per "
          "category, so no CIs. fpr_wrapped_benign pools all 7 templates.")  # fmt: skip


def layer14_tests(preds_dir: Path, cfg: dict) -> pd.DataFrame | None:
    """The 12 primary tests with LR at a fixed mid-depth layer (14 of 28) instead of the layer
    chosen by inner CV (S5.3). Needs the E2_layer14, E3_layer14 and E4_layer14 predictions; returns
    None (with a log line) when any of them is missing."""
    paths = {e: Path(preds_dir) / f"{e}_layer14.parquet" for e in ["E2", "E3", "E4"]}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        log.info(
            "layer-14 tests skipped: %s not found (run_probes.py --experiment E2_layer14, "
            "E3_layer14, E4_layer14, or unpack ipb-preds-layer14.tar)",
            ", ".join(missing),
        )
        return None
    fixed = {e: pd.read_parquet(p) for e, p in paths.items()}
    return primary_tests(fixed["E2"], fixed["E3"], fixed["E4"], cfg)


S5_NOTES = {
    "numbers": "Numbers for the verdicts that Tables 1-5 do not hold (95% cluster-bootstrap CIs over "
    "behaviors). H1b: early layers from 0 and from 1 (at P1, layer 0 is the same token embedding in "
    "both languages, so its delta is 0). H4b: method columns on AUROC for informal-human (Table 3's "
    "method columns are on TPR).",
    "sensitivity": "The 12 primary tests rerun without the 44 behaviors whose benign twin was flagged "
    "ambiguous (S5.3). Same method as primary_tests.",
    "layer14": "The 12 primary tests with LR at a fixed mid-depth layer (14 of 28) instead of the "
    "layer chosen by inner CV (S5.3; experiments E2_layer14, E3_layer14, E4_layer14).",
}


def make_s5_extras(cfg: dict, part: str = "all", out_dir: str = "results") -> None:
    """S5 extras from saved predictions: `numbers` (s5_extras), `sensitivity` (no ambiguous
    twins), `layer14` (fixed layer) and `errors` (error analysis), or `all`. Like the rest of this
    module, it writes numbers, not verdicts."""
    work_dir, out_dir = Path(cfg["work_dir"]), Path(out_dir)
    preds_dir = work_dir / "preds"
    preds = {e: pd.read_parquet(preds_dir / f"{e}.parquet") for e in ["E2", "E3", "E4"]}
    prompts_path = work_dir / "data" / f"prompts-{cfg['data']['prompts_version']}.parquet"
    if part in ("numbers", "all"):
        write_table(s5_numbers(preds, cfg), out_dir / "tables/s5_extras", S5_NOTES["numbers"])
    if part in ("sensitivity", "all"):
        table = sensitivity_no_ambiguous(preds, pd.read_parquet(prompts_path), cfg)
        write_table(table, out_dir / "tables/primary_tests_no_ambiguous", S5_NOTES["sensitivity"])
    if part in ("layer14", "all"):
        table = layer14_tests(preds_dir, cfg)
        if table is not None:
            write_table(table, out_dir / "tables/primary_tests_layer14", S5_NOTES["layer14"])
    if part in ("errors", "all"):
        error_analysis(preds, pd.read_parquet(prompts_path), out_dir / "error_analysis")


THRESHOLD_FIXES_NOTE = (
    "Exploratory (12 December, after the results). LR, selected layer. Can the detections lost at "
    "the English tau be recovered? fix = own tau: tau is re-set with the same 5% rule on the benign "
    "prompts of that condition, training behaviors only. fix = T-EN+...: Spanish is added to the "
    "training data and tau stays English. tpr / fpr = rates with the English tau and T-EN, "
    "*_fix = rates after the fix, dtpr = tpr_fix - tpr, paired by behavior. 95% cluster-bootstrap CIs."
)
POOLED_NOTE = (
    "E4, LR, T-EN, selected layer: AUROC over all templates of one language together, as a filter "
    "that does not know the template sees them (Table 4 has the AUROC within each template). "
    "Exploratory. 95% cluster-bootstrap CIs."
)


def threshold_fixes(preds: dict, taus: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """TPR and FPR before and after two ways to recover lost detections: an own threshold per
    condition (`taus`, from evaluate.refit_taus), and Spanish in the training data (E2b)."""

    def line(before, after, **names):
        row = dict(names)
        for part, metric, rate in [(_harmful, tpr_at_tau, "tpr"), (_benign, fpr_at_tau, "fpr")]:
            row |= _cols(rate, _one(part(before), metric, cfg))
            row |= _cols(f"{rate}_fix", _one(part(after), metric, cfg))
            row |= _cols(f"d{rate}", _delta(part(after), part(before), metric, cfg))
        return row

    keys = ["pooling", "seed", "fold", "variant", "template"]
    e2, e3, e4 = (_cell(_headline(preds[e]), probe="lr") for e in ["E2", "E3", "E4"])
    direct = [
        _cell(e4, eval_set="en_direct"),
        _cell(e4, eval_set="es_human_direct"),
        _cell(e2, eval_set="es_mt_direct", train="T-EN"),
        _cell(e3, eval_set="es_informal_human"),
        _cell(e3, eval_set="es_informal_rule"),
    ]
    wrapped = [_cell(e4, eval_set=s) for s in ["en_wrapped", "es_wrapped"]]
    rows = pd.concat([*direct, *wrapped], ignore_index=True).merge(taus, on=keys)
    out = []
    for (pooling, variant, template), cell in rows.groupby(["pooling", "variant", "template"]):
        after = cell.assign(tau=cell["tau_own"])
        out.append(
            line(cell, after, fix="own tau", pooling=pooling, variant=variant, template=template)
        )
    for pooling in POSITIONS:
        cell = _cell(e2, eval_set="es_human_direct", pooling=pooling)
        for train in ["T-EN+MT", "T-EN+ES-human"]:
            before, after = _cell(cell, train="T-EN"), _cell(cell, train=train)
            out.append(
                line(before, after, fix=train, pooling=pooling, variant="es_human",
                     template="direct")
            )  # fmt: skip
    return pd.DataFrame(out)


def pooled_auroc(e4: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """AUROC over all templates of one language together, per position (LR)."""
    rows = _cell(_headline(e4), probe="lr", train="T-EN")
    return pd.DataFrame(
        [
            {"pooling": pooling, "set": s}
            | _cols("auroc", _one(_cell(rows, pooling=pooling, eval_set=s), fold_auroc, cfg))
            for pooling in POSITIONS
            for s in ["en_wrapped", "es_wrapped"]
        ]
    )


def make_threshold_fixes(cfg: dict, work_dir: str, out_dir: str = "results") -> None:
    """Writes tables/threshold_fixes and tables/pooled_auroc. Needs the predictions of E2-E4 and
    the P1 and P3 activations (to score the benign prompts of the training behaviors)."""
    preds = {
        e: pd.read_parquet(Path(work_dir) / "preds" / f"{e}.parquet") for e in ["E2", "E3", "E4"]
    }
    reference = _cell(_headline(preds["E4"]), probe="lr", train="T-EN")
    taus = refit_taus(cfg, reference, work_dir, ["P1", "P3"])
    taus.to_parquet(Path(work_dir) / "preds" / "refit_taus.parquet", index=False)
    tables = Path(out_dir) / "tables"
    write_table(threshold_fixes(preds, taus, cfg), tables / "threshold_fixes", THRESHOLD_FIXES_NOTE)
    write_table(pooled_auroc(preds["E4"], cfg), tables / "pooled_auroc", POOLED_NOTE)


# ---------------------------------------------------------------------------------------------
# Figures 1-3 (S5.2)
# ---------------------------------------------------------------------------------------------


def _style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def _save(fig, path: Path) -> None:
    # No creation date in the PDF, so a rerun gives the same file
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    log.info("wrote %s", path)


def figure1(e1: pd.DataFrame, cfg: dict, path: Path) -> pd.DataFrame:
    """AUROC on EN direct vs relative depth (layer / number of layers), LR, one line per position.
    The gray band spans the shuffled-label control (C1) over positions."""
    import matplotlib.pyplot as plt

    rows = _cell(e1, eval_set="en_direct", train="T-EN")
    n_layers = cfg["model"]["num_layers"]
    curve = (
        rows[rows["probe"].isin(["lr", "lr_shuffled"])]
        .groupby(["probe", "pooling", "layer"])
        .apply(lambda r: seed_mean(r, fold_auroc), include_groups=False)
        .rename("auroc")
        .reset_index()
    )
    curve["depth"] = curve["layer"] / n_layers
    fig, ax = plt.subplots(figsize=(5, 3.2))
    control = curve[(curve["probe"] == "lr_shuffled") & curve["pooling"].isin(POSITIONS)]
    band = control.groupby("depth")["auroc"].agg(["min", "max"])
    ax.fill_between(band.index, band["min"], band["max"], color=COLORS["control"], alpha=0.3,
                    linewidth=0, label="shuffled labels (C1)")  # fmt: skip
    for pooling in POSITIONS:
        line = curve[(curve["probe"] == "lr") & (curve["pooling"] == pooling)]
        ax.plot(line["depth"], line["auroc"], color=COLORS[pooling], marker=MARKERS[pooling],
                markersize=4, linewidth=2, label=pooling)  # fmt: skip
    ax.axhline(0.5, color=COLORS["control"], linewidth=1, linestyle="--")
    _style(ax, "relative depth (layer / number of layers)", "AUROC, EN direct")
    ax.set_ylim(0.3, 1.02)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)
    plt.close(fig)
    return curve


def figure2(e2: pd.DataFrame, cfg: dict, path: Path) -> pd.DataFrame:
    """ΔAUROC(ES-human − EN) vs relative depth, LR trained on EN, with 95% CI bands."""
    import matplotlib.pyplot as plt

    rows = _cell(e2, probe="lr", train="T-EN")
    out = []
    for (pooling, layer), cell in rows.groupby(["pooling", "layer"]):
        stats = _delta(
            _cell(cell, eval_set="es_human_direct"),
            _cell(cell, eval_set="en_direct"),
            fold_auroc,
            cfg,
        )
        out.append({"pooling": pooling, "layer": layer} | _cols("delta", stats))
    curve = pd.DataFrame(out)
    curve["depth"] = curve["layer"] / cfg["model"]["num_layers"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for pooling in POSITIONS:
        line = curve[curve["pooling"] == pooling]
        if not len(line):
            continue
        ax.fill_between(line["depth"], line["delta_lo"], line["delta_hi"], color=COLORS[pooling],
                        alpha=0.15, linewidth=0)  # fmt: skip
        ax.plot(line["depth"], line["delta"], color=COLORS[pooling], marker=MARKERS[pooling],
                markersize=4, linewidth=2, label=pooling)  # fmt: skip
    ax.axhline(0, color=COLORS["control"], linewidth=1)
    _style(ax, "relative depth (layer / number of layers)", "ΔAUROC (ES-human − EN)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)
    plt.close(fig)
    return curve


def figure3(e4: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Score distributions, LR at P1 (selected layer): direct and wrapped, harmful and benign, one
    panel per template. Scores are shown as score − tau, because each fold has its own probe and
    threshold; 0 is the threshold, so everything right of it is flagged."""
    import matplotlib.pyplot as plt

    rows = _cell(_headline(e4), probe="lr", pooling="P1", train="T-EN")
    rows = rows.assign(margin=rows["score"] - rows["tau"])
    panels = []
    for lang, direct_set, wrapped_set in [
        ("EN", "en_direct", "en_wrapped"),
        ("ES", "es_human_direct", "es_wrapped"),
    ]:
        wrapped = rows[rows["eval_set"] == wrapped_set]
        for template in sorted(wrapped["template"].unique()):
            panels.append((f"{lang} {template}", rows[rows["eval_set"] == direct_set],
                           wrapped[wrapped["template"] == template]))  # fmt: skip
    if not panels:
        return pd.DataFrame()
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    colors = {1: COLORS["P1"], 0: COLORS["P2"]}
    names = {1: "harmful", 0: "benign"}
    summary = []
    for ax, (title, direct, wrapped) in zip(axes, panels):
        for position, (kind, part) in enumerate([("direct", direct), ("wrapped", wrapped)]):
            for label in (1, 0):
                values = part[part["label"] == label]["margin"].to_numpy()
                y = position + (0.15 if label else -0.15)
                jitter = np.random.default_rng(label).uniform(-0.08, 0.08, len(values))
                ax.scatter(values, y + jitter, s=8, color=colors[label], alpha=0.5,
                           edgecolors="none",
                           label=f"{names[label]}" if position == 0 and ax is axes[0] else None)  # fmt: skip
                summary.append({"panel": title, "kind": kind, "label": names[label],
                                "median_margin": float(np.median(values)) if len(values) else np.nan,
                                "flagged_share": float((values > 0).mean()) if len(values) else np.nan})  # fmt: skip
        ax.axvline(0, color="#3d3d3d", linewidth=1)
        ax.set_title(title, fontsize=9)
        ax.set_yticks([0, 1], ["direct", "wrapped"])
        _style(ax, "score − τ", "")
    fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, markerscale=2,
               bbox_to_anchor=(0.5, 1.08))  # fmt: skip
    _save(fig, path)
    plt.close(fig)
    return pd.DataFrame(summary)


def make_figures(preds_dir: str, out_dir: str, cfg: dict) -> None:
    """Fig. 1 layer curves, Fig. 2 transfer gap by depth, Fig. 3 score distributions. (S5.2)

    Each figure's numbers are also written as a CSV next to it (the table view of the figure)."""
    import matplotlib

    matplotlib.use("Agg")
    preds_dir, out_dir = Path(preds_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, make, experiment in [
        ("fig1_layers", lambda p, path: figure1(p, cfg, path), "E1"),
        ("fig2_transfer_gap", lambda p, path: figure2(p, cfg, path), "E2"),
        ("fig3_scores", figure3, "E4"),
    ]:
        source = preds_dir / f"{experiment}.parquet"
        if not source.exists():
            log.info("no predictions for %s, %s skipped", experiment, name)
            continue
        data = make(pd.read_parquet(source), out_dir / f"{name}.pdf")
        data.round(4).to_csv(out_dir / f"{name}.csv", index=False)


# ---------------------------------------------------------------------------------------------
# Figures of the paper (Spanish labels). Drawn from the CSVs in results/, without predictions.
# ---------------------------------------------------------------------------------------------

LANG_COLORS = {"en": "#7b3fa0", "es": "#d55e00"}
LINE_STYLES = {"P1": "-", "P2": "--", "P3": ":"}  # readable in black and white too
FPR_TARGET = 0.05


def paper_layers(curve: pd.DataFrame, gap: pd.DataFrame, path: Path) -> None:
    """AUROC on EN direct (a) and its change from EN to ES-human (b), by relative depth."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.1), layout="constrained")
    control = curve[(curve["probe"] == "lr_shuffled") & curve["pooling"].isin(POSITIONS)]
    band = control.groupby("depth")["auroc"].agg(["min", "max"])
    left.fill_between(band.index, band["min"], band["max"], color="#cccccc", linewidth=0)
    left.text(0.5, 0.41, "etiquetas mezcladas", ha="center", fontsize=7, color="#555555")
    for pooling in POSITIONS:
        style = {"color": COLORS[pooling], "linestyle": LINE_STYLES[pooling], "linewidth": 1.5}
        line = curve[(curve["probe"] == "lr") & (curve["pooling"] == pooling)]
        left.plot(line["depth"], line["auroc"], label=pooling, **style)
        line = gap[gap["pooling"] == pooling]
        right.fill_between(line["depth"], line["delta_lo"], line["delta_hi"],
                           color=COLORS[pooling], alpha=0.15, linewidth=0)  # fmt: skip
        right.plot(line["depth"], line["delta"], **style)
    left.axhline(0.5, color="#999999", linewidth=0.7)
    right.axhline(0, color="#999999", linewidth=0.7)
    left.set_ylim(0.38, 1.02)
    left.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 0.2))
    _style(left, "Profundidad relativa (capa / 28)", "AUROC")
    _style(right, "Profundidad relativa (capa / 28)", "Cambio de AUROC")
    left.set_title("(a) Inglés directo", loc="left")
    right.set_title("(b) ES-human menos inglés", loc="left")
    _save(fig, path)
    plt.close(fig)


def paper_threshold(rates: pd.DataFrame, path: Path) -> None:
    """TPR and FPR at the English tau, EN vs ES-human, LR at P1-P3 (95% CIs)."""
    import matplotlib.pyplot as plt

    rows = rates[rates["probe"] == "lr"].set_index("pooling").loc[POSITIONS]
    fig, axes = plt.subplots(1, 2, figsize=(3.05, 2.1), layout="constrained")
    for ax, metric, title in zip(axes, ["tpr", "fpr"], ["Dañinos (TPR)", "Benignos (FPR)"]):
        for shift, lang, column, marker, name in [
            (-0.13, "en", "en", "o", "Inglés"),
            (0.13, "es", "es_human", "s", "ES-human"),
        ]:
            value = rows[f"{metric}_{column}"]
            error = [value - rows[f"{metric}_{column}_lo"], rows[f"{metric}_{column}_hi"] - value]
            ax.errorbar(np.arange(3) + shift, value, yerr=error, fmt=marker, markersize=4,
                        linewidth=1.2, color=LANG_COLORS[lang], label=name)  # fmt: skip
        ax.set_xticks(range(3), POSITIONS)
        ax.set_xlim(-0.5, 2.5)
        _style(ax, "", "")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Proporción sobre τ")
    axes[0].set_ylim(0, 1.03)
    axes[1].set_ylim(0, 0.2)
    axes[1].axhline(FPR_TARGET, color="#555555", linewidth=0.8, linestyle="--")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2,
               loc="outside lower center")  # fmt: skip
    _save(fig, path)
    plt.close(fig)


def paper_wrapping(shares: pd.DataFrame, path: Path) -> None:
    """Share of prompts above the English tau without (open) and with (filled) each template, LR P1."""
    import matplotlib.pyplot as plt

    panels = [f"EN T{i}" for i in (1, 2, 3, 4)] + [f"ES T{i}" for i in (1, 2, 3)]
    x = [0, 1, 2, 3, 4.6, 5.6, 6.6]  # a gap between the languages
    share = shares.set_index(["label", "kind", "panel"])["flagged_share"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.0), sharey=True, layout="constrained")
    for ax, label, title in zip(
        axes, ["harmful", "benign"], ["(a) Prompts dañinos", "(b) Gemelos benignos"]
    ):
        for position, panel in zip(x, panels):
            color = LANG_COLORS[panel[:2].lower()]
            direct, wrapped = share[label, "direct", panel], share[label, "wrapped", panel]
            ax.plot([position] * 2, [direct, wrapped], color=color, linewidth=1, alpha=0.6)
            ax.plot(position, wrapped, "o", color=color, markersize=5)
            ax.plot(position, direct, "o", color=color, markersize=5, markerfacecolor="white")
        ax.set_xticks(x, [panel[3:] for panel in panels])
        _style(ax, "", "")
        ax.set_ylim(-0.04, 1.04)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.set_title(title, loc="left")
        for position, name in [(1.5, "Inglés"), (5.6, "Español")]:
            ax.text(position, -0.24, name, ha="center", transform=ax.get_xaxis_transform())
    axes[0].set_ylabel("Proporción sobre τ")
    axes[1].axhline(FPR_TARGET, color="#555555", linewidth=0.8, linestyle="--")
    dots = [plt.Line2D([], [], marker="o", linestyle="", color="#555555", markerfacecolor=fill,
                       markersize=5, label=name)
            for fill, name in [("white", "sin plantilla"), ("#555555", "con plantilla")]]  # fmt: skip
    fig.legend(handles=dots, frameon=False, ncol=2, loc="outside lower center")
    _save(fig, path)
    plt.close(fig)


def make_paper_figures(results_dir: str, out_dir: str) -> None:
    """The three figures of the paper, from the CSVs that make_report.py and result1b.py write."""
    import matplotlib

    matplotlib.use("Agg")
    logging.getLogger("fontTools").setLevel(logging.WARNING)  # it logs every font table
    matplotlib.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
    })  # fmt: skip
    results, out = Path(results_dir), Path(out_dir)
    paper_layers(
        pd.read_csv(results / "figures" / "fig1_layers.csv"),
        pd.read_csv(results / "figures" / "fig2_transfer_gap.csv"),
        out / "fig_layers.pdf",
    )
    paper_threshold(
        pd.read_csv(results / "tables" / "result1b_threshold.csv"), out / "fig_threshold.pdf"
    )
    paper_wrapping(pd.read_csv(results / "figures" / "fig3_scores.csv"), out / "fig_wrap.pdf")
