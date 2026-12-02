"""Print the environment and compare it with requirements.lock (plan S0.1).

python scripts/env_report.py configs/llama32_3b.yaml [--work-dir DIR] [--write-lock] [--skip-model]

Writes meta.json to <work-dir>/env. With --write-lock it also writes <work-dir>/env/requirements.lock
(run it once on Kaggle, then commit that file at the repo root). Without it, the run fails if the
installed versions differ from the committed lock.
"""

import argparse
from pathlib import Path

from intentprobe.config import (
    environment_info,
    load_config,
    lock_mismatches,
    set_seed,
    setup_logging,
    write_lock,
    write_meta,
)
from intentprobe.extract import check_date_string

LOCK = Path(__file__).parents[1] / "requirements.lock"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--work-dir", help="output root (default: config work_dir)")
    parser.add_argument("--write-lock", action="store_true", help="write a new requirements.lock")
    parser.add_argument(
        "--skip-model", action="store_true", help="skip the date check (needs the HF token)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    log = setup_logging()
    set_seed(cfg["seed"])
    out_dir = Path(args.work_dir or cfg["work_dir"]) / "env"

    for name, version in environment_info().items():
        log.info("%s %s", name, version)
    write_meta(out_dir, cfg)
    if not args.skip_model:
        check_date_string(cfg)
        log.info("chat template uses the pinned date %s", cfg["chat_template"]["date_string"])
    if args.write_lock:
        write_lock(out_dir / "requirements.lock")
        log.info("wrote %s; commit it at the repo root", out_dir / "requirements.lock")
    else:
        mismatches = lock_mismatches(LOCK)
        for pkg, (locked, installed) in mismatches.items():
            log.error("%s: lock has %s, installed is %s", pkg, locked, installed)
        if mismatches:
            raise SystemExit(1)
        log.info("installed versions match %s", LOCK.name)


if __name__ == "__main__":
    main()
