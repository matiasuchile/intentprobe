"""Run one experiment from the config's `experiments` section (plan Stage 3).

python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2 [--work-dir DIR]
    [--prompts FILE] [--acts-root DIR] [--e5-dir DIR] [--jobs N]

The inputs default to the work-dir layout. On Kaggle, pass the paths of the attached datasets.
--jobs runs N split seeds in parallel; use the number of physical cores. It does not change the
results.
"""

import argparse
from pathlib import Path

from intentprobe.config import load_config, set_seed, setup_logging
from intentprobe.evaluate import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--experiment", required=True, help="e.g. sanity, E1, ..., E5")
    parser.add_argument("--work-dir", help="root with acts/ and preds/ (default: config work_dir)")
    parser.add_argument("--prompts", help="prompts-<version>.parquet (default: <work-dir>/data/)")
    parser.add_argument("--acts-root", help="directory that contains acts/ (default: work dir)")
    parser.add_argument("--e5-dir", help="directory with embeddings.npy and index.parquet")
    parser.add_argument("--jobs", type=int, default=1, help="split seeds run in parallel")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.experiment not in cfg["experiments"]:
        parser.error(f"unknown experiment {args.experiment!r}; see the config's experiments")
    log = setup_logging()
    set_seed(cfg["seed"])
    preds = run_experiment(
        cfg,
        args.experiment,
        str(Path(args.work_dir or cfg["work_dir"])),
        prompts_path=args.prompts,
        acts_root=args.acts_root,
        e5_dir=args.e5_dir,
        n_jobs=args.jobs,
    )
    log.info("%s: %d prediction rows", args.experiment, len(preds))


if __name__ == "__main__":
    main()
