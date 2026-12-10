# intentprobe

Does a probe on Llama-3.2-3B's hidden states detect **harmful intent**, or surface features that
come with it? We test probes trained on English under three shifts (English → Spanish, informal
Chilean Spanish, jailbreak wrapping) with topic-matched benign controls.
CC6205-1 NLP, Universidad de Chile.

| Document | What it is |
|---|---|
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | The plan (v2): hypotheses, steps, decisions. Source of truth |
| [TRACKER.md](TRACKER.md) | Day-by-day checklist |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Two-page overview |
| [CHANGES.md](CHANGES.md) | What changed from the v1 plan |
| [archive/](archive/) | History: v1 plan, teacher's proposal, assignment report, the two pilot notebooks |
| [docs/DATA.md](docs/DATA.md) | Where the prompts come from |
| [docs/decisions.md](docs/decisions.md) | Choices made after the plan was committed |
| [docs/kaggle.md](docs/kaggle.md) | How to run the Kaggle notebooks |

## Setup

Local (CPU: data building, probes, tables, tests). Python ≥ 3.11; Kaggle uses 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",model" for transformers (GPU steps)
pytest && ruff check . && ruff format --check .
```

Kaggle (GPU steps): copy [notebooks/kaggle/runner_template.ipynb](notebooks/kaggle/runner_template.ipynb),
set its parameters cell, add the `HF_TOKEN` secret, then *Save Version → Save & Run All*.
Outputs we keep go to Google Drive with a checksum (see [docs/kaggle.md](docs/kaggle.md)).

## Layout

```
configs/llama32_3b.yaml      the single config: model, data, extraction, evaluation, experiments
src/intentprobe/
  config.py                  config loading, seeds, logging, HF token, meta.json
  data.py                    prompt table: JBB, MT drafts, informal Spanish, templates, external sets
  extract.py                 chat rendering, token spans, activation / e5 caching
  probes.py                  DiM, logistic regression, MLP, text baselines, controls
  evaluate.py                behavior-grouped folds, metrics, statistics, run loop
  report.py                  tables, verdicts, figures from saved predictions
scripts/                     one entry point per stage, each takes the config path
notebooks/kaggle/            runner template
tests/                       focused tests (splits, metrics, perturbation, config)
```

## Reproducing the results

Every result comes from one command. Run them in order; artifact versions get filled in as they exist.

| Result | Command | Runs on | Artifact |
|---|---|---|---|
| Version lock (S0.1), once | `python scripts/env_report.py configs/llama32_3b.yaml --write-lock` | Kaggle GPU | `requirements.lock` |
| Environment check (S0.1) | `python scripts/env_report.py configs/llama32_3b.yaml` | Kaggle GPU | |
| Annotation sheets (S1.1) | `python scripts/build_data.py configs/llama32_3b.yaml --sheets-only` | CPU | `outputs/data/sheets/` (local; needs the `model` extra) |
| Check of the returned sheets (S1.2) | `python scripts/build_data.py configs/llama32_3b.yaml --check-sheets` | CPU | log only |
| Prompt table (S1.5) | `python scripts/build_data.py configs/llama32_3b.yaml` (the two steps below also do this) | CPU | in the output of the steps below |
| Activations (S2.2) | `python scripts/extract.py configs/llama32_3b.yaml` | Kaggle GPU | `ipb-pass2.tar` (pass 1: `ipb-pass1.tar`, development only); checksums in [compute_log.md](results/compute_log.md) |
| Pass 1 vs pass 2 (S2.2) | `python scripts/extract.py configs/llama32_3b.yaml --compare <pass1>/prompts-v1 <pass2>/prompts-v2` | CPU | `pass_consistency.csv` |
| e5 embeddings (S2.3) | `python scripts/extract.py configs/llama32_3b.yaml --e5` | Kaggle GPU | `ipb-e5-v2.tar`, checksum in [compute_log.md](results/compute_log.md) |
| Sanity check vs pilot (S3.1) | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment sanity` | CPU | |
| Table 1, Fig. 1 (E1) | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment E1` | CPU | `ipb-preds-e1-e2.tar`, checksum in [compute_log.md](results/compute_log.md) |
| Table 2, Fig. 2 (E2) | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2` | CPU | `ipb-preds-e1-e2.tar` |
| Table 3 (E3) | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment E3` | CPU | |
| Table 4, Fig. 3 (E4) | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment E4` | CPU | |
| Table 5 (E5) | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment E5` | CPU | |
| All tables and figures (S5.1–S5.2; verdicts are written by hand) | `python scripts/make_report.py configs/llama32_3b.yaml` | CPU | |
| Sensitivity at layer 14 (S5.3), predictions | `python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2_layer14` (then `E3_layer14`, `E4_layer14`) | CPU | `ipb-preds-layer14.tar`, checksum in [compute_log.md](results/compute_log.md) |
| S5 extras, sensitivity tables and error analysis (S5.1, S5.3) | `python scripts/s5_extras.py configs/llama32_3b.yaml` | CPU | `results/tables/s5_extras.csv`, `primary_tests_no_ambiguous.csv`, `primary_tests_layer14.csv`, `results/error_analysis/` |

`run_probes.py` takes `--jobs N` to run N split seeds in parallel (N = physical cores, e.g. 4 on
a laptop). It changes only the speed, not the predictions.

Status: not yet run.
