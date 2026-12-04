"""Build the prompt table (plan Stage 1).

python scripts/build_data.py configs/llama32_3b.yaml [--work-dir DIR] [--sheets-only | --check-sheets]
"""

import argparse
from pathlib import Path

from intentprobe import data
from intentprobe.config import load_config, set_seed, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--work-dir", help="output root (default: config work_dir)")
    parser.add_argument(
        "--sheets-only", action="store_true", help="only write the annotation sheets (S1.1)"
    )
    parser.add_argument(
        "--check-sheets", action="store_true", help="only check the returned sheets (S1.2)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging()
    set_seed(cfg["seed"])
    out_dir = Path(args.work_dir or cfg["work_dir"]) / "data"

    if args.sheets_only:
        data.write_annotation_sheets(cfg, out_dir / "sheets")
        return

    if args.check_sheets:
        data.check_sheets(cfg)
        return

    data.write_prompt_table(cfg, out_dir)


if __name__ == "__main__":
    main()
