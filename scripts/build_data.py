"""Build the prompt table (plan Stage 1).

python scripts/build_data.py configs/llama32_3b.yaml [--work-dir DIR] [--sheets-only]
"""

import argparse
from pathlib import Path

from intentprobe import data
from intentprobe.config import load_config, set_seed, setup_logging, write_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--work-dir", help="output root (default: config work_dir)")
    parser.add_argument(
        "--sheets-only", action="store_true", help="only write the annotation sheets (S1.1)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    log = setup_logging()
    set_seed(cfg["seed"])
    out_dir = Path(args.work_dir or cfg["work_dir"]) / "data"

    if args.sheets_only:
        jbb = data.load_jbb(cfg)
        es_mt = data.machine_translate(list(jbb["harmful_goal"]) + list(jbb["benign_goal"]), cfg)
        data.write_annotation_sheets(jbb, es_mt, out_dir)
        return

    prompts = data.build_prompt_table(cfg)
    data.validate_prompt_table(prompts)
    version = cfg["data"]["prompts_version"]
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts.to_parquet(out_dir / f"prompts-{version}.parquet", index=False)
    write_meta(out_dir, cfg, prompts_version=version, n_prompts=len(prompts))
    log.info("wrote %d prompts to %s", len(prompts), out_dir)


if __name__ == "__main__":
    main()
