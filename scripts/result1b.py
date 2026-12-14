"""Result 1b: the EN-calibrated threshold tau does not transfer to Spanish.

Paired rates at tau, ES minus EN, on the same behaviors, from preds/E2.parquet (T-EN, selected
layer). Same method as report.py: per-fold tau, mean over split seeds, 95% cluster bootstrap over
behaviors (B from the config). Exploratory: not a pre-registered hypothesis.
Usage: python result1b.py <repo_dir> <out_dir>
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from intentprobe.evaluate import fpr_at_tau, tpr_at_tau
from intentprobe.report import _benign, _cell, _cols, _delta, _harmful, _headline, _one

cfg = yaml.safe_load((repo / "configs/llama32_3b.yaml").read_text())
e2 = pd.read_parquet(repo / "outputs/preds/E2.parquet")
head = _cell(_headline(e2), train="T-EN")

rows = []
for probe in ["lr", "dim", "mlp"]:
    for pooling in ["P1", "P2", "P3"]:
        cell = _cell(head, probe=probe, pooling=pooling)
        en = _cell(cell, eval_set="en_direct")
        line = {"probe": probe, "pooling": pooling}
        for name, es_set in [("es_human", "es_human_direct"), ("es_mt", "es_mt_direct")]:
            es = _cell(cell, eval_set=es_set)
            if name == "es_human":
                line |= _cols("tpr_en", _one(_harmful(en), tpr_at_tau, cfg))
                line |= _cols("fpr_en", _one(_benign(en), fpr_at_tau, cfg))
            line |= _cols(f"tpr_{name}", _one(_harmful(es), tpr_at_tau, cfg))
            line |= _cols(f"fpr_{name}", _one(_benign(es), fpr_at_tau, cfg))
            line |= _cols(f"dtpr_{name}", _delta(_harmful(es), _harmful(en), tpr_at_tau, cfg))
            line |= _cols(f"dfpr_{name}", _delta(_benign(es), _benign(en), fpr_at_tau, cfg))
        # Shift of the harmful scores relative to tau (median of score - tau, mean over seeds)
        for name, part in [("en", en), ("es_human", _cell(cell, eval_set="es_human_direct"))]:
            h = _harmful(part)
            line[f"median_margin_harmful_{name}"] = float(
                h.assign(m=h["score"] - h["tau"]).groupby("seed")["m"].median().mean()
            )
        rows.append(line)
        print(
            probe,
            pooling,
            {
                k: round(v, 3)
                for k, v in line.items()
                if isinstance(v, float) and not k.endswith(("_lo", "_hi"))
            },
            flush=True,
        )

table = pd.DataFrame(rows).round(4)
out.mkdir(parents=True, exist_ok=True)
table.to_csv(out / "result1b_threshold.csv", index=False)
print(table.to_string())
