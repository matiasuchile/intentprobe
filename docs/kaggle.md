# Kaggle notes (S0.2)

Code runs on Kaggle only through copies of
[runner_template.ipynb](../notebooks/kaggle/runner_template.ipynb). Each copy runs one script at a
pinned commit. The output we keep goes to Google Drive with a checksum
(see below).

## Runners

Edit only the parameters cell. Always set `REF` to a commit hash or tag.

| Notebook | Accelerator | `SCRIPT` | `EXTRAS` | `ARGS` | Input to attach |
|---|---|---|---|---|---|
| `ipb-env` (S0.1) | GPU T4 ×2 | `env_report.py` | `model` | none | none |
| `ipb-extract-3b` | GPU T4 ×2 | `extract.py` | `model,dev` | none | none |
| `ipb-embed-e5` | GPU T4 ×2 | `extract.py` | `model` | `--e5` | none |

Both build the prompt table themselves (about 10 seconds on CPU) and save it in their output, so no
input has to be attached. The table only depends on the commit: the config pins every dataset.

For the first `ipb-extract-3b` run, set `TESTS = "tests/test_extract_gpu.py"` (S2.1). The run stops if a
test fails. Only one GPU is used.

Every notebook needs internet on and the secrets `HF_TOKEN` and `GITHUB_TOKEN` attached
(Add-ons → Secrets).

## Artifacts are .tar files on Google Drive

An attached notebook output follows the newest version (test below), so a later job could silently
read different data. We therefore keep each artifact as one file with a checksum (a number that
changes if the file changes).

1. After the run, pack the output in the same session (files are lost when it ends):
   `!cd /kaggle/working && tar -cf ipb-pass2.tar acts data && sha256sum ipb-pass2.tar`
2. Download the file and check that `sha256sum` gives the same value.
3. Upload it to Google Drive, shared with the team's accounts only. It contains harmful prompts. Never
   replace a file: a new run gets a new name.
   - `ipb-pass1.tar`, `ipb-pass2.tar` (`acts/` and `data/`)
   - `ipb-e5-v2.tar` (`e5/` and `data/`)
4. Add the name, `created_utc` and checksum to `results/compute_log.md`.
5. To use it: check `sha256sum`, then, from the repo root,
   `mkdir -p outputs && tar -xf ipb-pass2.tar -C outputs`.

Unpack pass 1 and pass 2 into different folders if you need both `data/` folders.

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
