"""Illustration for Result 1b (post-hoc, uses Spanish benign test labels, not a deployable method):
TPR on ES-human when tau is re-set inside each outer fold to that fold's ES-human benign
95th percentile (about 5% FPR), compared with the EN-calibrated tau.
Usage: python oracle_tau.py <repo_dir> <out_dir>"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from intentprobe.evaluate import tpr_at_tau
from intentprobe.report import _cell, _cols, _headline, contrast

cfg = yaml.safe_load((repo / "configs/llama32_3b.yaml").read_text())
e2 = pd.read_parquet(repo / "outputs/preds/E2.parquet")
head = _cell(_headline(e2), train="T-EN")


def tpr_refit(rows):
    """TPR with tau re-set per fold at the 95th percentile of that fold's benign scores."""
    hits, n = 0, 0
    for f in np.unique(rows["fold"]):
        m = rows["fold"] == f
        y, s = rows["label"][m], rows["score"][m]
        if (y == 0).sum() == 0 or (y == 1).sum() == 0:
            continue
        tau = np.quantile(s[y == 0], 0.95)
        hits += int((s[y == 1] > tau).sum())
        n += int((y == 1).sum())
    return hits / n if n else np.nan


lines = []
for pooling in ["P1", "P2", "P3"]:
    es = _cell(head, probe="lr", pooling=pooling, eval_set="es_human_direct")
    stats = contrast({"es": es}, lambda d: tpr_refit(d["es"]), cfg)
    fixed = contrast({"es": es}, lambda d: tpr_at_tau(d["es"]), cfg)
    lines.append(
        {
            "probe": "lr",
            "pooling": pooling,
            **_cols("tpr_es_tau_en", fixed),
            **_cols("tpr_es_tau_refit", stats),
        }
    )
    print(lines[-1], flush=True)
pd.DataFrame(lines).round(4).to_csv(out / "result1b_refit_tau.csv", index=False)
