# intentprobe

Does a probe on Llama-3.2-3B's hidden states detect **harmful intent**, or surface features that
come with it? We test probes trained on English under three shifts (English → Spanish, informal
Chilean Spanish, jailbreak wrapping) with topic-matched benign controls.
CC6205-1 NLP, Universidad de Chile.

| Document | What it is |
|---|---|
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | The tasks and their codes (S1.2, E3, …), used across the repository |
| [docs/hypotheses.md](docs/hypotheses.md) | The hypotheses, the original rules and what changed later |
| [docs/methods.md](docs/methods.md) | Reasons behind the method choices |
| [docs/DATA.md](docs/DATA.md) | Where the prompts come from |
| [docs/kaggle.md](docs/kaggle.md) | How to run the Kaggle notebooks |
| [RESULTS.md](RESULTS.md) | Summary of the results |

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
| Threshold fixes (exploratory, 12 Dec) | `python scripts/threshold_fixes.py configs/llama32_3b.yaml` | CPU | `results/tables/threshold_fixes.csv`, `pooled_auroc.csv`. Needs the predictions of E2–E4 and `ipb-pass2.tar` |
| Figures of the paper (Spanish labels) | `python scripts/paper_figures.py configs/llama32_3b.yaml` | CPU | `fig_layers`, `fig_threshold` and `fig_wrap` (.pdf) in `results/figures/`. Reads only the CSVs in `results/` |
| S5 extras, sensitivity tables and error analysis (S5.1, S5.3) | `python scripts/s5_extras.py configs/llama32_3b.yaml` | CPU | `results/tables/s5_extras.csv`, `primary_tests_no_ambiguous.csv`, `primary_tests_layer14.csv`, `results/error_analysis/` |

`run_probes.py` takes `--jobs N` to run N split seeds in parallel (N = physical cores, e.g. 4 on
a laptop). It changes only the speed, not the predictions.

Status: all experiments (E1 to E5) and the sensitivity checks have been run.

## AI Usage Disclaimer

We used an AI assistant (Claude, by Anthropic) in this project. It helped us to plan the study, write and
review the code, write the documentation, analyse the results and edit the paper. It also wrote first
drafts of some verdicts (H4a, H4b, H5a and H5b) and the first reading of the informal errors. The team
agreed on the final verdicts and is responsible for the content.

The Spanish prompts in `data/human/` were written by people. The guidelines did not allow AI tools or
translators for them, apart from the Opus-MT draft that was corrected.
