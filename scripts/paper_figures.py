"""Draw the three figures of the paper with Spanish labels, from the CSVs in results/.

    python scripts/paper_figures.py configs/llama32_3b.yaml

Needs no predictions or GPU. Writes fig_layers, fig_threshold and fig_wrap (.pdf).
"""

import argparse

from intentprobe.config import load_config, set_seed, setup_logging
from intentprobe.report import make_paper_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--results", default="results", help="folder with tables/ and figures/")
    parser.add_argument("--out", default="results/figures", help="output folder")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    set_seed(cfg["seed"])
    make_paper_figures(args.results, args.out)


if __name__ == "__main__":
    main()
