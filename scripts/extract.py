"""Cache hidden states (default) or e5 embeddings for every prompt (plan Stage 2).

python scripts/extract.py configs/llama32_3b.yaml [--work-dir DIR] [--e5] [--prompts PATH]

python scripts/extract.py configs/llama32_3b.yaml --compare PASS1 PASS2

Without --prompts, the prompt table is built first and saved in <work-dir>/data.
--compare only compares two passes (S2.2); PASS1 and PASS2 are their acts/.../prompts-<version>
folders. The table is saved as <work-dir>/pass_consistency.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

from intentprobe import data, extract
from intentprobe.config import load_config, set_seed, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--prompts", help="read this prompts-<version>.parquet instead")
    parser.add_argument("--work-dir", help="output root (default: config work_dir)")
    parser.add_argument("--e5", action="store_true", help="e5 embeddings (baseline B4) instead")
    parser.add_argument("--compare", nargs=2, metavar=("PASS1", "PASS2"), help="compare two passes")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log = setup_logging()
    set_seed(cfg["seed"])
    work_dir = Path(args.work_dir or cfg["work_dir"])
    if args.compare:
        work_dir.mkdir(parents=True, exist_ok=True)
        extract.compare_passes(*args.compare).to_csv(work_dir / "pass_consistency.csv", index=False)
        return

    if args.prompts:
        prompts = pd.read_parquet(args.prompts)
        log.info("%d prompts from %s", len(prompts), args.prompts)
    else:
        prompts = data.write_prompt_table(cfg, work_dir / "data")

    if args.e5:
        extract.embed_e5(cfg, prompts, work_dir)
    else:
        extract.extract_activations(cfg, prompts, work_dir)


if __name__ == "__main__":
    main()
