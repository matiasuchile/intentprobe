"""S5 extras built only from saved predictions (S5.1, S5.3): the numbers the verdicts need that
Tables 1-5 do not contain (H1b, H1c, H4b on AUROC), the 12 primary tests without the ambiguous
twins and at a fixed layer 14, and the error analysis.

    python scripts/s5_extras.py configs/llama32_3b.yaml [--part numbers|sensitivity|layer14|errors]

Writes results/tables/s5_extras, primary_tests_no_ambiguous and primary_tests_layer14 (.csv and
.md) and results/error_analysis/. The layer-14 part needs the E2_layer14, E3_layer14 and
E4_layer14 predictions (ipb-preds-layer14.tar); without them it is skipped with a log line.
"""

import argparse

from intentprobe.config import load_config, setup_logging
from intentprobe.report import make_s5_extras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument(
        "--part", choices=["numbers", "sensitivity", "layer14", "errors", "all"], default="all"
    )
    args = parser.parse_args()
    setup_logging()
    make_s5_extras(load_config(args.config), args.part)


if __name__ == "__main__":
    main()
