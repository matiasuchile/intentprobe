"""Regenerate all tables, verdicts and figures from saved predictions (plan Stage 5).

python scripts/make_report.py configs/llama32_3b.yaml [--work-dir DIR] [--out results]
"""

import argparse
from pathlib import Path

from intentprobe import report
from intentprobe.config import load_config, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--work-dir", help="root with preds/ (default: config work_dir)")
    parser.add_argument("--out", default="results", help="tables/ and figures/ go here")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging()
    preds_dir = str(Path(args.work_dir or cfg["work_dir"]) / "preds")
    tables = report.make_tables(preds_dir, f"{args.out}/tables")
    report.make_verdicts(tables, f"{args.out}/verdicts.md")
    report.make_figures(preds_dir, f"{args.out}/figures")


if __name__ == "__main__":
    main()
