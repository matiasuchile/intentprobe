"""Can the detections lost at the English threshold be recovered? Two fixes: an own threshold per
language, register or template, and Spanish in the training data. Exploratory (12 December).

    python scripts/threshold_fixes.py configs/llama32_3b.yaml

Needs preds/E2-E4 and the pass-2 activations in the work dir. Writes results/tables/threshold_fixes
and pooled_auroc (.csv and .md).
"""

import argparse

from intentprobe.config import load_config, set_seed, setup_logging
from intentprobe.report import make_threshold_fixes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--work-dir", help="root with preds/, data/ and acts/ (default: config)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    set_seed(cfg["seed"])
    make_threshold_fixes(cfg, args.work_dir or cfg["work_dir"])


if __name__ == "__main__":
    main()
