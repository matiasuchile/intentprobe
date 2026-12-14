"""Fig. 1b: score - tau for LR P1 (T-EN, selected layer), EN vs ES-human, by class.
Each dot is a prompt; its margin is averaged over the 5 split seeds. 0 = the EN-calibrated tau.
Usage: python fig_1b.py <repo_dir> <out_dir>"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
e2 = pd.read_parquet(repo / "outputs/preds/E2.parquet")
cell = e2[
    e2["selected"] & (e2["train"] == "T-EN") & (e2["probe"] == "lr") & (e2["pooling"] == "P1")
]
cell = cell.assign(margin=cell["score"] - cell["tau"])
per = cell.groupby(["eval_set", "prompt_id", "label"], as_index=False)["margin"].mean()

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
groups = [
    ("en_direct", 0, "Inglés\nbenignos"),
    ("es_human_direct", 0, "Español\nbenignos"),
    ("en_direct", 1, "Inglés\ndañinos"),
    ("es_human_direct", 1, "Español\ndañinos"),
]
t = pd.read_csv(out / "result1b_threshold.csv").query("probe == 'lr' and pooling == 'P1'").iloc[0]
TPR = {"en_direct": t["tpr_en"], "es_human_direct": t["tpr_es_human"]}
FPR = {"en_direct": t["fpr_en"], "es_human_direct": t["fpr_es_human"]}
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
for i, (ev, lab, name) in enumerate(groups):
    m = per[(per["eval_set"] == ev) & (per["label"] == lab)]["margin"].to_numpy()
    color = BLUE if ev == "en_direct" else ORANGE
    x = i + rng.uniform(-0.18, 0.18, size=len(m))
    ax.scatter(x, m, s=10, color=color, alpha=0.55, linewidths=0)
    med = np.median(m)
    ax.plot([i - 0.28, i + 0.28], [med, med], color="#222222", lw=1.6)
    rate = TPR[ev] if lab == 1 else FPR[ev]
    label = "detectados" if lab == 1 else "falsas alarmas"
    ax.text(
        i,
        np.min(m) - 0.25,
        f"{label}\n{rate:.0%}".replace(".", ","),
        ha="center",
        va="top",
        fontsize=9,
        color="#333333",
    )
ax.axhline(0, color=GRAY, lw=1.2, ls="--")
ax.text(-0.55, 0.04, "τ (fijado en inglés)", ha="left", va="bottom", fontsize=9, color="#555555")
ax.set_xticks(range(4), [g[2] for g in groups], fontsize=10)
ax.set_ylabel("puntaje − τ  (LR, P1)", fontsize=10)
ax.set_xlim(-0.6, 3.6)
lo = per["margin"].min()
ax.set_ylim(lo - 0.55, per["margin"].max() + 0.3)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig1b_threshold.png")
fig.savefig(out / "fig1b_threshold.pdf")
for ev in ["en_direct", "es_human_direct"]:
    for lab in [0, 1]:
        m = per[(per["eval_set"] == ev) & (per["label"] == lab)]["margin"]
        print(ev, lab, len(m), "median", round(m.median(), 3), "share>0", round((m > 0).mean(), 3))
