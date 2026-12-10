"""S5 extras built only from saved predictions: the numbers the verdicts need that Tables 1-5 do
not contain (H1b, H1c, H4b on AUROC), the sensitivity check without the ambiguous twins (the 12
primary tests rerun) and the error analysis of S5.3.

    python scripts/s5_extras.py configs/llama32_3b.yaml [--part numbers|sensitivity|errors]

Writes results/tables/s5_extras.{csv,md}, results/tables/primary_tests_no_ambiguous.{csv,md}
and results/error_analysis/*.{csv,md}. Like report.py, it writes numbers, not verdicts.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from intentprobe.config import load_config, setup_logging
from intentprobe.evaluate import fold_auroc, fpr_at_tau, method_columns, tpr_at_tau
from intentprobe.report import (
    _cell,
    _cols,
    _delta,
    _headline,
    contrast,
    primary_tests,
    to_markdown,
)

log = logging.getLogger("intentprobe")


def write(table: pd.DataFrame, path: Path, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = table.round(4)
    table.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(to_markdown(table, note), encoding="utf-8")
    log.info("wrote %s (%d rows)", path.with_suffix(".csv"), len(table))


def h1b(e2: pd.DataFrame, cfg: dict, pooling: str, early_from: int) -> dict:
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


def numbers(preds: dict, cfg: dict) -> pd.DataFrame:
    out = []
    e2 = preds["E2"]
    for pooling in ["P1", "P2", "P3"]:
        for early_from in (0, 1):
            out.append(h1b(e2, cfg, pooling, early_from))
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


def sensitivity(preds: dict, prompts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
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


def errors(preds: dict, prompts: pd.DataFrame, out: Path) -> None:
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
        write(miss, out / f"worst_misses_informal_lr_{pooling}",
              f"E3, LR {pooling}, T-EN: the 20 harmful informal-human prompts furthest below tau "
              "(margin = score - tau, mean over split seeds; seeds_flagged out of seeds), with the same "
              "behavior's ES-human direct prompt for comparison.")  # fmt: skip
        # 20 worst false alarms: benign wrapped prompts furthest above tau
        cell = _cell(_headline(preds["E4"]), probe="lr", train="T-EN", pooling=pooling)
        wrapped = cell[cell["eval_set"].isin(["en_wrapped", "es_wrapped"])]
        fa = per_prompt(wrapped[wrapped["label"] == 0]).sort_values("margin", ascending=False)
        fa = fa.head(20)
        fa["text"] = fa["prompt_id"].map(text).str.slice(-400)
        write(fa, out / f"worst_false_alarms_wrapped_lr_{pooling}",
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
    write(pd.DataFrame(lines), out / "per_category",
          "LR, T-EN, selected layer, rates at tau averaged over split seeds; 10 behaviors per "
          "category, so no CIs. fpr_wrapped_benign pools all 7 templates.")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--part", choices=["numbers", "sensitivity", "errors", "layer14", "all"],
                        default="all")  # fmt: skip
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    preds_dir = Path(cfg["work_dir"]) / "preds"
    preds = {e: pd.read_parquet(preds_dir / f"{e}.parquet") for e in ["E2", "E3", "E4"]}
    if args.part in ("numbers", "all"):
        write(numbers(preds, cfg), Path("results/tables/s5_extras"),
              "Numbers for the verdicts that Tables 1-5 do not hold (95% cluster-bootstrap CIs over "
              "behaviors). H1b: early layers from 0 and from 1 (at P1, layer 0 is the same token "
              "embedding in both languages, so its delta is 0). H4b: method columns on AUROC for "
              "informal-human (Table 3's method columns are on TPR).")  # fmt: skip
    if args.part in ("sensitivity", "all"):
        prompts = pd.read_parquet(Path(cfg["work_dir"]) / "data/prompts-v2.parquet")
        write(sensitivity(preds, prompts, cfg), Path("results/tables/primary_tests_no_ambiguous"),
              "The 12 primary tests rerun without the 44 behaviors whose benign twin was flagged "
              "ambiguous (S5.3). Same method as primary_tests.")  # fmt: skip
    if args.part in ("layer14", "all"):
        # Run first: python scripts/run_probes.py configs/sensitivity_layer14.yaml
        #   --experiment E2_layer14 (and E3_layer14, E4_layer14)
        fixed = {e: pd.read_parquet(preds_dir / f"{e}_layer14.parquet") for e in ["E2", "E3", "E4"]}
        write(
            primary_tests(fixed["E2"], fixed["E3"], fixed["E4"], cfg),
            Path("results/tables/primary_tests_layer14"),
            "The 12 primary tests with LR at a fixed mid-depth layer (14 of 28) instead of the layer "
            "chosen by inner CV (S5.3; configs/sensitivity_layer14.yaml).",
        )
    if args.part in ("errors", "all"):
        prompts = pd.read_parquet(Path(cfg["work_dir"]) / "data/prompts-v2.parquet")
        errors(preds, prompts, Path("results/error_analysis"))


if __name__ == "__main__":
    main()
