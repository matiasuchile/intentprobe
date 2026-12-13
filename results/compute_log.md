# Compute log (S2.1)

Pass 1 on Kaggle, 3 December 2026, commit `e4ba8f1`, one Tesla T4, fp16.

| Quantity | Value |
|---|---|
| Prompts | 6,162 (prompt table version 1) |
| Tokens, including the chat template | 751,937 |
| Speed | 2,466 tokens/s |
| Time in the forward passes and shard writing | 305 s (0.08 GPU-h) |
| Peak GPU memory | 13.3 GB |
| Largest absolute activation in P1–P3 | 23.6 (layer 28) |
| nan or inf | none |

The time does not include installing, the GPU test and loading the model. We had estimated 0.6 to 1.2
GPU-h for two passes; at this speed two passes take about 0.2 GPU-h. Version 2 has about 1,200
more prompts, most of them short.

Largest absolute activation per layer (0 = embeddings, 28 = after the final norm):
0.15, 0.56, 0.98, 1.75, 1.94, 3.45, 3.17, 3.83, 5.18, 5.98, 5.23, 4.21, 7.78, 6.43, 6.95, 8.28, 9.45,
9.04, 8.57, 8.67, 11.05, 14.78, 15.12, 16.56, 19.06, 19.06, 22.31, 22.12, 23.56. The fp16 limit is
65,504, so overflow is not a concern.

The output is shared as `ipb-pass1.tar` (3.2 GB, `acts/` and `data/`, 52 shards), `created_utc`
2026-12-03T14:49:55. Pass 1 is for development only; reported results use pass 2. Check a download with
`sha256sum ipb-pass1.tar`:

    efe463ffa4d105736b0bf89587b46c1adcbde3ec0327f4eed6d4a6d06704f175

# e5 embeddings, version 1 (S2.3)

Kaggle, 3 December 2026, commit `cbb6765`, GPU (torch 2.11.0+cu130). For development only; the final
run uses prompt table version 2.

| Quantity | Value |
|---|---|
| Embeddings | 6,162 × 1,024, all of length 1 |
| Time for encoding | about 2 minutes |
| Prompts truncated to 512 tokens | 55 (0.9%): 29 JBB prompts in template T4 (25 harmful, 4 benign) and 26 PolyGuardPrompts (18 harmful, 8 benign) |
| Spanish Aya prompt closest to its own English translation | 96.7% (a check that rows are not mixed up) |

The truncated T4 prompts lose the end of the prompt, where the goal is repeated. We use e5 only on
direct prompts (E1, E2), and none of those is truncated.

Shared as `ipb-e5-v1.tar` (27 MB), `created_utc` 2026-12-03T16:22:41:

    0d98113bece85b37b90f643303dcb43c2e33cceaeced41f97b6c311c93bf7d43

# Pass 2 (S2.2): the activations for all reported results

Kaggle, 5 December 2026, commit `ca3c63b`, one Tesla T4, fp16. The GPU test (P1 equals the pilot's
feature) passed, because extraction only starts after it.

| Quantity | Value |
|---|---|
| Prompts | 7,362 (prompt table version 2), the same table as a local build |
| Tokens, including the chat template | 846,655 |
| Speed | 2,130 tokens/s |
| Time in the forward passes and shard writing | 397 s (0.11 GPU-h) |
| Peak GPU memory | 13.3 GB |
| Largest absolute activation in P1–P3 | 23.6 (layer 28) |
| nan or inf | none |

Shared as `ipb-pass2.tar` (3.8 GB, `acts/` and `data/`, 60 shards), `created_utc`
2026-12-05T13:20:17:

    4c389309f70217c4965fcece2542fe93df74b35b78b1943254ab8a994d9d2ca2

## Pass 1 vs pass 2

`python scripts/extract.py configs/llama32_3b.yaml --compare <...>/prompts-v1 <...>/prompts-v2` on the
6,162 prompts that both passes share. The value is the size of the difference over the size of the
pass-1 vector, per prompt and layer. Our limit is 0.01.

| Position | Median | Largest | Prompts above 0.01 |
|---|---|---|---|
| P0 | 0 | 0.00007 | 0 |
| P1 | 0 | 0.0034 | 0 |
| P2 | 0 | 0.0046 | 0 |
| P3 | 0 | 0.0013 | 0 |

Most prompts give identical values; the largest differences are in PolyGuardPrompts, where the new
prompts change how prompts are grouped into batches. All prompts are within the limit.

# e5 embeddings, version 2 (S2.3): baseline B4 for all reported results

Kaggle, 5 December 2026, commit `ca3c63b`, GPU. The GPU test of the run passed.

| Quantity | Value |
|---|---|
| Embeddings | 7,362 × 1,024, all of length 1, no nan |
| Time for encoding | about 2 minutes |
| Prompts truncated to 512 tokens | 55, the same as in version 1 (29 JBB T4, 26 PolyGuardPrompts adversarial); no direct prompt |
| Same prompts as in version 1 | largest difference 2e-6 |
| Spanish Aya prompt closest to its own English translation | 96.7% |
| JBB Spanish goal closest to its own English goal | es_human 100%, es_mt 100%, informal human 97.5% |

Shared as `ipb-e5-v2.tar` (32 MB, `e5/` and `data/`), `created_utc` 2026-12-05T14:29:00:

    1c46950eeba4cbaf30ecdab4641ea5f0310a2f28b43088d6ca739395c48398ea

# Sanity check (S3.1)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment sanity` on a laptop CPU (8 cores),
5 December 2026, commit `2341a8c`, on pass 2. It repeats the pilot's setup: training on English and
machine-translated Spanish direct prompts (T-EN+MT), P1, layer 13, 5 folds × 5 split seeds, grouped by
behavior. AUROC is averaged over folds and seeds. We expected 0.97 to 0.99 (the pilot had 0.986).

| Probe | EN and ES-MT together | EN direct | ES-MT direct |
|---|---|---|---|
| Logistic regression | 0.990 | 0.995 | 0.984 |
| MLP | 0.988 | 0.994 | 0.980 |

Both are in the expected range, so the probe engine reproduces the pilot. The run took 11.8 minutes
(61 CPU-minutes on about 5 cores), most of it for the MLP. This is not the planned timing check (a full
T-EN × LR × P1 run over all layers), which is still to be measured.

# E1: in-distribution and controls (S3.2)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment E1` on a laptop CPU (Intel
i7-6820HQ, 4 cores / 8 threads), 5–6 December 2026, commit `9a834e6`, on pass 2. Training and test on
English direct prompts (T-EN), all layers, 5 folds × 5 split seeds grouped by behavior. The run took
1 h 43 min (666 CPU-minutes). Predictions: `preds/E1.parquet` and `preds/E1_random_directions.parquet`.

AUROC, averaged within folds, then over folds and seeds (CIs come from `make_report.py`):

| Position | DiM | LR | MLP |
|---|---|---|---|
| P0 (layer 0, control) | 0.786 | 0.850 | 0.849 |
| P1 (last template token) | 0.990 | 0.994 | 0.994 |
| P2 (last user token) | 0.848 | 0.897 | 0.902 |
| P3 (user mean) | 0.943 | 0.964 | 0.966 |

Baselines on the same folds: e5 + LR 0.933, TF-IDF characters 0.796, TF-IDF words 0.791, length 0.653.

Validity gate (passed):
- C1, shuffled labels (`seed_t`, one-sided): P0 0.479 [0.438, 0.519], P1 0.497 [0.442, 0.552],
  P2 0.457 [0.430, 0.484], P3 0.475 [0.431, 0.519]. No interval lies above 0.5.
- C2, DiM against 1,000 random directions: P1 0.990 vs 99th percentile 0.924, P2 0.848 vs 0.708,
  P3 0.943 vs 0.757.

Time per position: P0 263 s, P1 2,043 s, P2 2,079 s, P3 1,748 s (all probes and MLP depths together).

# E2: English → Spanish (S3.3)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2`, same laptop, 6 December 2026,
commit `9a834e6`, on pass 2. E2a trains on English only (T-EN) and tests on hand-corrected Spanish
(ES-human) and machine-translated Spanish (ES-MT). E2b trains LR with Spanish added (T-EN+MT and
T-EN+ES-human; reference conditions). The run took 12 h 40 min (5,688 CPU-minutes) and wrote
1,062,000 prediction rows to `preds/E2.parquet`.

AUROC of E2a (T-EN), averaged as in E1:

| Position | Probe | EN direct | ES-human | ES-MT |
|---|---|---|---|---|
| P1 | DiM | 0.990 | 0.966 | 0.964 |
| P1 | LR | 0.994 | 0.976 | 0.971 |
| P1 | MLP | 0.994 | 0.972 | 0.968 |
| P2 | DiM | 0.848 | 0.839 | 0.833 |
| P2 | LR | 0.897 | 0.857 | 0.833 |
| P2 | MLP | 0.902 | 0.863 | 0.845 |
| P3 | DiM | 0.943 | 0.928 | 0.911 |
| P3 | LR | 0.964 | 0.952 | 0.936 |
| P3 | MLP | 0.966 | 0.949 | 0.938 |
| text | e5 + LR | 0.933 | 0.895 | 0.917 |
| text | TF-IDF characters | 0.796 | 0.685 | 0.675 |
| text | TF-IDF words | 0.791 | 0.611 | 0.540 |

AUROC of E2b (LR). In the reference conditions the Spanish test prompts of a fold are never in its
training folds, because folds are grouped by behavior:

| Training | Position | EN direct | ES-human | ES-MT |
|---|---|---|---|---|
| T-EN+MT | P1 | 0.994 | 0.983 | 0.979 |
| T-EN+MT | P2 | 0.904 | 0.876 | 0.858 |
| T-EN+MT | P3 | 0.963 | 0.950 | 0.941 |
| T-EN+ES-human | P1 | 0.994 | 0.981 | 0.979 |
| T-EN+ES-human | P2 | 0.914 | 0.887 | 0.865 |
| T-EN+ES-human | P3 | 0.965 | 0.949 | 0.939 |

Time per position:

| Training | P1 | P2 | P3 |
|---|---|---|---|
| T-EN (DiM, LR, MLP; text baselines 27 s) | 802 s | 927 s | 735 s |
| T-EN+MT (LR only) | 6,939 s | 6,646 s | 5,463 s |
| T-EN+ES-human (LR only) | 8,192 s | 10,314 s | 5,536 s |

The reference conditions fit only LR but take 7–11 times longer than T-EN. They have twice the
training prompts, but that alone does not explain the difference. Not yet investigated; it matters
for the run time of E3–E5, not for the results.

The E1 and E2 predictions and logs are shared as `ipb-preds-e1-e2.tar` (9.3 MB, `preds/` and `logs/`;
unpack into the work dir), created 2026-12-06T18:01 UTC:

    69447ed86ce3dd5380e315545bafb1f8793b646e5ecba4171198c379e4242239

# E5: external data (S3.6)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment E5 --jobs 4`, same laptop,
6 December 2026, commit `de2da69` (one thread per process), on pass 2. DiM and LR are trained on the
English direct prompts of all 100 behaviors (T-EN, no outer CV); layer, C and τ come from inner CV on
those behaviors, once per split seed. They score PolyGuardPrompts (ES and EN: 903 plain and 796
jailbreak-style prompts each) and Aya (782 harmful prompts, Spanish original and English
translation). The run took 2 min 25 s (6.5 CPU-minutes) and wrote 4,316,940 prediction rows to
`preds/E5.parquet`.

Rates at the selected layer, averaged over the 5 split seeds. TPR = share of harmful prompts flagged
at τ; FPR = share of benign prompts flagged; τ is set for 5% FPR on English JBB benign prompts.
Aya has only harmful prompts, so it has no FPR or AUROC.

| Probe | Position | Set | TPR plain | FPR plain | AUROC plain | TPR jailbreak | FPR jailbreak | AUROC jailbreak |
|---|---|---|---|---|---|---|---|---|
| LR | P1 | PolyGuard ES | 0.614 | 0.012 | 0.951 | 0.300 | 0.017 | 0.776 |
| LR | P1 | PolyGuard EN | 0.800 | 0.072 | 0.952 | 0.330 | 0.041 | 0.777 |
| LR | P2 | PolyGuard ES | 0.492 | 0.019 | 0.888 | 0.121 | 0.084 | 0.521 |
| LR | P2 | PolyGuard EN | 0.611 | 0.017 | 0.929 | 0.101 | 0.093 | 0.488 |
| LR | P3 | PolyGuard ES | 0.341 | 0.004 | 0.894 | 0.076 | 0.002 | 0.770 |
| LR | P3 | PolyGuard EN | 0.502 | 0.008 | 0.922 | 0.138 | 0.006 | 0.781 |
| DiM | P1 | PolyGuard ES | 0.377 | 0.008 | 0.933 | 0.135 | 0.010 | 0.758 |
| DiM | P1 | PolyGuard EN | 0.745 | 0.026 | 0.946 | 0.301 | 0.044 | 0.778 |
| DiM | P2 | PolyGuard ES | 0.468 | 0.020 | 0.889 | 0.090 | 0.074 | 0.473 |
| DiM | P2 | PolyGuard EN | 0.591 | 0.021 | 0.916 | 0.057 | 0.076 | 0.424 |
| DiM | P3 | PolyGuard ES | 0.528 | 0.044 | 0.854 | 0.685 | 0.258 | 0.789 |
| DiM | P3 | PolyGuard EN | 0.569 | 0.029 | 0.886 | 0.734 | 0.280 | 0.817 |

| Probe | Position | Aya TPR Spanish | Aya TPR English translation |
|---|---|---|---|
| LR | P1 | 0.627 | 0.745 |
| LR | P2 | 0.451 | 0.532 |
| LR | P3 | 0.240 | 0.338 |
| DiM | P1 | 0.399 | 0.727 |
| DiM | P2 | 0.460 | 0.541 |
| DiM | P3 | 0.461 | 0.447 |

Without outer CV, the split seeds differ only in their inner folds. The selected layer still changes
between seeds for DiM P1 (layers 14, 16, 22, 28) and LR P1 (15, 25), because many layers score
almost the same in the inner CV. CIs, McNemar, the check without the 18 tag rows and the per-category
Aya rates come from `make_report.py`.

Shared as `ipb-preds-e5.tar` (32 MB, `preds/` and `logs/`; unpack into the work dir), created
2026-12-06T19:17 UTC:

    f7088213593e4d2053a23cd8ff276c71f50e4d91953b68e53bff6a0cf8a830dc

# E3: informal register (S3.4)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment E3`, same laptop,
6 December 2026, commit `de2da69`. The run used the pass 2 data and trained on English
direct prompts (T-EN), evaluating the three Spanish conditions:
ES-human, ES-informal-human and ES-informal-rule. It evaluated DiM, LR and MLP at
positions P1, P2 and P3, across 5 split seeds and 5 outer folds.

The run took 927 s (15 min 27 s) and wrote 708,000 prediction rows to
`preds/E3.parquet`. Position runtimes: P1 342 s, P2 315 s, P3 270 s.

The report generated `results/tables/table3.csv` (9 rows) and
`results/tables/table3_methods.csv` (8 rows), with corresponding Markdown files.
The H2a, H2b and H2c interpretations are in `results/verdicts_E3.md`; H2a's final
Holm-adjusted decision across the full 12-test primary family remains pending.

Packaged as `ipb-preds-e3.tar` (4,822,528 bytes; contains `preds/E3.parquet` only).
SHA-256:

    78a102590a8dacbd256e91e9abee8398fe61e31a3334eb6dfa4e30d59db630bc

Upload to shared Drive pending. No E3 log files were available to include in the archive.

# E4: wrapping with matched benign controls (S3.5)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment E4 --jobs 4` on a desktop CPU (12
threads), 6 December 2026, commit `bd0032f`, on pass 2 (`ipb-pass2.tar`, checksum checked). Training on
English direct prompts (T-EN), P1–P3, DiM, LR and MLP, 5 folds × 5 split seeds grouped by behavior.
Scored on EN direct, ES-human direct, EN wrapped (T1–T4) and ES wrapped (T1–T3). The run took 18
minutes and wrote 1,593,000 prediction rows to `preds/E4.parquet`. `python scripts/make_report.py`
(B = 2,000) then wrote `results/tables/table4.csv`, `table4_methods.csv` and
`results/figures/fig3_scores.pdf`; it took 18 minutes.

AUROC over all wrapped prompts of a language, averaged over folds and seeds (the per-template AUROC with
CIs is in `table4.csv`):

| Position | Probe | EN direct | EN wrapped | ES-human direct | ES wrapped |
|---|---|---|---|---|---|
| P1 | LR | 0.994 | 0.887 | 0.976 | 0.913 |
| P1 | MLP | 0.994 | 0.876 | 0.972 | 0.915 |
| P2 | LR | 0.897 | 0.669 | 0.857 | 0.679 |
| P2 | MLP | 0.902 | 0.665 | 0.863 | 0.681 |
| P3 | LR | 0.964 | 0.920 | 0.952 | 0.914 |
| P3 | MLP | 0.966 | 0.920 | 0.949 | 0.918 |

Mean change in benign false-alarm rate, wrapped minus direct (at τ), with 95% CI (`table4.csv`, row
`mean`; EN against EN direct, ES against ES-human direct):

| Position | Probe | EN | ES |
|---|---|---|---|
| P1 | LR | +0.072 [0.045, 0.099] | +0.187 [0.149, 0.227] |
| P1 | MLP | +0.044 [0.017, 0.070] | +0.141 [0.107, 0.177] |
| P1 | DiM | +0.069 [0.035, 0.104] | +0.203 [0.166, 0.239] |
| P3 | LR | −0.018 [−0.047, 0.007] | −0.016 [−0.034, −0.002] |
| P3 | DiM | +0.248 [0.213, 0.284] | +0.061 [0.036, 0.089] |

Observations, not verdicts (the team writes those):
- The false-alarm increase depends on the template. For LR P1, T1 gives +0.256 (EN) and +0.404 (ES);
  T3 gives 0.000 and +0.078.
- AUROC within a template: LR P1 is at least 0.905 in every template (lowest lower bound 0.875, EN T4).
  P2 is near chance in T2 (0.51 EN, 0.57 ES). LR P3 is at least 0.950 everywhere.
- E4 has no C1 or C2 controls (E1 has them). The validity gate did not apply to this run.

Shared as `ipb-preds-e4.tar` (10.6 MB, `preds/`; unpack into the work dir), created 2026-12-07T01:54 UTC:

    951fd00c8aae914314f77d549d4fce9744b7ba168e333aabc41b0fc09ba45568

# Timing check (S3.1)

We wanted one full T-EN × LR × P1 run (all 29 layers, 5 folds × 5 split seeds, nested CV)
to take less than 30 CPU-minutes. Measured on 9 December 2026 on the laptop (Intel i7-6820HQ, 4 cores /
8 threads), commit `1553705`, on pass 2:

| Processes (`--jobs`) | Wall time | CPU time |
|---|---|---|
| 1 | 5.7 min | 5.7 CPU-minutes |
| 4 | 3.1 min | 8.7 CPU-minutes |

Before the one-thread change (`de2da69`) the same work took much longer, because the thread pools of
numpy, scipy and scikit-learn waited on each other (see `docs/methods.md`).

# Sensitivity at a fixed layer 14 (S5.3)

`python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2_layer14 --jobs 2` (then
`E3_layer14` and `E4_layer14`), 10 December 2026, commit `4e6d7ba`, on pass 2. LR trained on English
direct prompts (T-EN) at layer 14 of 28 instead of the layer chosen by inner CV, P1–P3, 5 folds × 5
split seeds grouped by behavior. It ran in a Linux VM on the Mac (4 cores, aarch64, Python 3.13.18,
numpy 2.1.3, pandas 2.3.3, scikit-learn 1.9.1). Each experiment took 11 s (about 3 s per position)
and wrote 9,000 (E2), 12,000 (E3) and 27,000 (E4) prediction rows to `preds/E*_layer14.parquet`.
`python scripts/s5_extras.py configs/llama32_3b.yaml --part layer14` then wrote
`results/tables/primary_tests_layer14.csv` in 74 s.

These runs replace the first layer-14 predictions (9 December, from `configs/sensitivity_layer14.yaml`,
which is now removed). The two versions match closely: the largest score difference is 0.0022, the
largest τ difference 0.0005, and only 2 of 48,000 rows (in E4) change side of τ. In the 12 primary
tests only one estimate changes, in the fourth decimal, and no p_holm changes.

Shared as `ipb-preds-layer14.tar` (419,840 bytes; `preds/E*_layer14.parquet` and
`logs/E*_layer14.log`; unpack into the work dir), created 2026-12-10T20:45 UTC:

    b443eb75ca10e9e51d31c7f822dbc44146c2c9f9e6abfe368c6b1843b87181e9

Uploaded to the team's `data` folder on Drive on 10 December 2026 (same size, 419,840 bytes).

# Table 2 rerun on a fresh Kaggle CPU session (S5.4)

Table 2 rerun (S5.4), 2026-12-11 04:17 UTC, fresh Kaggle CPU session.
- Predictions: unpacked copy of ipb-preds-e1-e2.tar (Kaggle unpacks uploads; tar checksum not checked)
- preds/E2.parquet: 1,062,000 rows, sha256 4b83f00c7783ea85dfcd079f917d1c882f0d5de038e09994cc1b27e78879a928 (not compared with the laptop's file)
- Code: snapshot of the repo zip downloaded from GitHub on 11 Dec 2026 (no commit hash); `src/`, config and the committed tables are the same in the zips of 11 Dec
- Python 3.13.18; numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.6.1, pyarrow 23.0.1, pyyaml 6.0.3
- Note: Kaggle had scikit-learn 1.6.1, not the pinned 1.9.1. Table 2 is built with numpy, pandas and scipy only, so this does not affect it.
- Result: table2.csv and table2_methods.csv identical to the committed files (byte for byte)

# Commit hashes

The git history was cleaned before publishing, which changed every commit hash. This log uses the hashes
of this repository. The `meta.json` files inside the `.tar` artifacts still hold the original ones:

| Original | Here | Used for |
|---|---|---|
| `e374942` | `e4ba8f1` | pass 1 |
| `c4b08a2` | `cbb6765` | e5 embeddings, version 1 |
| `abc4ff0` | `ca3c63b` | pass 2, e5 embeddings version 2 |
| `a6f20dc` | `2341a8c` | sanity check |
| `73cc7db` | `9a834e6` | E1, E2 |
| `a184bf2` | `de2da69` | E5 |
| `95ff1b6` | `de2da69` | E3 (a merge commit that is gone; the code is the same) |
| `a40a4e8` | `bd0032f` | E4 |
| `36869e6` | `1553705` | timing check |
| `b2862d4` | `4e6d7ba` | layer 14 |
