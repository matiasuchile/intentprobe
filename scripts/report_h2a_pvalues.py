"""Exploratory E3 analysis: unadjusted one-sided bootstrap p-values for H2a.

This script does NOT produce the official H2a verdict. It tests whether
delta TPR (informal-human minus ES-human) is below zero. The project criterion
also requires a point estimate <= -0.10, a confidence interval below zero,
and no increase in benign FPR. The final decision requires Holm correction
across the full 12-test primary family.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from intentprobe.config import load_config
from intentprobe.evaluate import cluster_bootstrap, seed_mean, tpr_at_tau


def main():
    parser = argparse.ArgumentParser(
        description="Calculate unadjusted H2a bootstrap p-values for E3."
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="configs/llama32_3b.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    preds_path = Path(cfg["work_dir"]) / "preds" / "E3.parquet"

    if not preds_path.exists():
        raise FileNotFoundError(f"Predictions not found: {preds_path}")

    preds = pd.read_parquet(preds_path)

    rows = preds[
        preds["selected"]
        & (preds["train"] == "T-EN")
        & (preds["probe"] == "lr")
    ]

    columns = ["label", "score", "tau", "fold", "seed", "behavior_id"]
    results = []

    for pooling in ["P1", "P2", "P3"]:
        informal = rows[
            (rows["pooling"] == pooling)
            & (rows["eval_set"] == "es_informal_human")
            & (rows["label"] == 1)
        ]

        human = rows[
            (rows["pooling"] == pooling)
            & (rows["eval_set"] == "es_human_direct")
            & (rows["label"] == 1)
        ]

        if informal.empty or human.empty:
            raise ValueError(f"Missing predictions for {pooling}")

        parts = {"informal": informal, "human": human}
        frame = pd.concat(
            [
                part[columns].assign(part=name)
                for name, part in parts.items()
            ],
            ignore_index=True,
        )

        def metric(r):
            informal_rows = {
                c: v[r["part"] == "informal"]
                for c, v in r.items()
                if c != "part"
            }
            human_rows = {
                c: v[r["part"] == "human"]
                for c, v in r.items()
                if c != "part"
            }
            return (
                tpr_at_tau(informal_rows)
                - tpr_at_tau(human_rows)
            )

        estimate = seed_mean(frame, metric)
        samples = cluster_bootstrap(
            frame,
            metric,
            group="behavior_id",
            reps=cfg["evaluation"]["bootstrap_reps"],
            seed=cfg["seed"],
        )

        if np.isnan(samples).any():
            raise ValueError(f"NaN bootstrap samples for {pooling}")

        wrong_side = int(np.sum(samples >= 0))
        p_value = (1 + wrong_side) / (len(samples) + 1)

        results.append({
            "pooling": pooling,
            "probe": "lr",
            "train": "T-EN",
            "contrast": "informal_human_minus_es_human",
            "delta_tpr": estimate,
            "wrong_side_replicates": wrong_side,
            "bootstrap_replicates": len(samples),
            "p_value": p_value,
            "adjustment": "unadjusted",
        })

    output = Path("results/tables/table3_h2a_pvalues.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output, index=False)

    print(f"Saved: {output}")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
