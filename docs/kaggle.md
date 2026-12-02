# Kaggle notes (S0.2)

Code runs on Kaggle only through copies of
[runner_template.ipynb](../notebooks/kaggle/runner_template.ipynb). Each copy runs one script at a
pinned commit. The output we keep becomes a private dataset (see below).

## Runners

Edit only the parameters cell. Always set `REF` to a commit hash or tag.

| Notebook | Accelerator | `SCRIPT` | `EXTRAS` | `ARGS` | Input to attach |
|---|---|---|---|---|---|
| `ipb-env` (S0.1) | GPU T4 ×2 | `env_report.py` | `model` | none | none |
| `ipb-build-data` | none (CPU) | `build_data.py` | `model` (tokenizer for the length table) | none | none |
| `ipb-extract-3b` | GPU T4 ×2 | `extract.py` | `model,dev` | `--prompts <path>` | dataset `ipb-build-data-v…` |
| `ipb-embed-e5` | GPU T4 ×2 | `extract.py` | `model` | `--prompts <path> --e5` | dataset `ipb-build-data-v…` |

For the first `ipb-extract-3b` run, set `TESTS = "tests/test_extract_gpu.py"` (S2.1). The run stops if a
test fails. Only one GPU is used.

Every notebook needs internet on and the secrets `HF_TOKEN` and `GITHUB_TOKEN` attached
(Add-ons → Secrets).

## Artifacts are private datasets

An attached notebook output follows the newest version (test below), so a later job could silently
read different data. We use the plan's fallback (S0.2): every artifact we keep becomes a private
dataset.

1. Run the runner with *Save & Run All*. Files made in the editor or with *Quick Save* are not kept.
2. Make a **private** dataset from that version's *Output* tab. If there is no such button, download
   the files and upload them (*Create → Dataset*). If Kaggle offers automatic updates, turn them off.
3. Name it after the artifact and version, and never update it. A new version is a new dataset:
   - `ipb-build-data-v1`, `ipb-build-data-v2`
   - `ipb-extract-3b-pass1`, `ipb-extract-3b-pass2`
   - `ipb-embed-e5-v2`
4. Add the dataset name and the `created_utc` from its `meta.json` to the README table.
5. In the next runner, attach the dataset and put the path in `ARGS`. Find the path with
   `!find -L /kaggle/input -maxdepth 6`.
6. After the run, check in its log or input panel that it read that dataset.

## Test of notebook outputs (2 Dec)

One notebook wrote a `meta.json`. A second notebook had it attached as input. The first was saved
again with *Save & Run All*, which changed `created_utc` from 18:33 to 18:38 (times as noted). The
input panel has no version selector.

| Reading in the second notebook | `created_utc` |
|---|---|
| Before the new save | 18:33 |
| A: cell rerun, same session | 18:33 |
| B: session stopped and started again | 18:38 |
| C: the second notebook's own *Save & Run All* | 18:38 |

A new session reads the newest output. Attached outputs are found under
`/kaggle/input/notebooks/<user>/<notebook>/`.
