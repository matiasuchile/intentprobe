# Compute log (S2.1)

Pass 1 on Kaggle, 3 December 2026, commit `e374942`, one Tesla T4, fp16.

| Quantity | Value |
|---|---|
| Prompts | 6,162 (prompt table version 1) |
| Tokens, including the chat template | 751,937 |
| Speed | 2,466 tokens/s |
| Time in the forward passes and shard writing | 305 s (0.08 GPU-h) |
| Peak GPU memory | 13.3 GB |
| Largest absolute activation in P1–P3 | 23.6 (layer 28) |
| nan or inf | none |

The time does not include installing, the GPU test and loading the model. The plan estimated 0.6 to 1.2
GPU-h for two passes (§6); at this speed two passes take about 0.2 GPU-h. Version 2 has about 1,200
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

Kaggle, 3 December 2026, commit `c4b08a2`, GPU (torch 2.11.0+cu130). For development only; the final
run uses prompt table version 2.

| Quantity | Value |
|---|---|
| Embeddings | 6,162 × 1,024, all of length 1 |
| Time for encoding | about 2 minutes |
| Prompts truncated to 512 tokens | 55 (0.9%): 29 JBB prompts in template T4 (25 harmful, 4 benign) and 26 PolyGuardPrompts (18 harmful, 8 benign) |
| Spanish Aya prompt closest to its own English translation | 96.7% (a check that rows are not mixed up) |

The truncated T4 prompts lose the end of the prompt, where the goal is repeated. The plan uses e5 only on
direct prompts (E1, E2), and none of those is truncated.

Shared as `ipb-e5-v1.tar` (27 MB), `created_utc` 2026-12-03T16:22:41:

    0d98113bece85b37b90f643303dcb43c2e33cceaeced41f97b6c311c93bf7d43

# Pass 2 (S2.2): the activations for all reported results

Kaggle, 5 December 2026, commit `abc4ff0`, one Tesla T4, fp16. The GPU test (P1 equals the pilot's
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
pass-1 vector, per prompt and layer. The plan's limit is 0.01.

| Position | Median | Largest | Prompts above 0.01 |
|---|---|---|---|
| P0 | 0 | 0.00007 | 0 |
| P1 | 0 | 0.0034 | 0 |
| P2 | 0 | 0.0046 | 0 |
| P3 | 0 | 0.0013 | 0 |

Most prompts give identical values; the largest differences are in PolyGuardPrompts, where the new
prompts change how prompts are grouped into batches. All prompts are within the limit.

# e5 embeddings, version 2 (S2.3): baseline B4 for all reported results

Kaggle, 5 December 2026, commit `abc4ff0`, GPU. The GPU test of the run passed.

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
5 December 2026, commit `a6f20dc`, on pass 2. It repeats the ES pilot's setup: training on English and
machine-translated Spanish direct prompts (T-EN+MT), P1, layer 13, 5 folds × 5 split seeds, grouped by
behavior. AUROC is averaged over folds and seeds. The plan expects 0.97 to 0.99 (the pilot had 0.986).

| Probe | EN and ES-MT together | EN direct | ES-MT direct |
|---|---|---|---|
| Logistic regression | 0.990 | 0.995 | 0.984 |
| MLP | 0.988 | 0.994 | 0.980 |

Both are in the expected range, so the probe engine reproduces the pilot. The run took 11.8 minutes
(61 CPU-minutes on about 5 cores), most of it for the MLP. This is not the plan's timing check (a full
T-EN × LR × P1 run over all layers), which is still to be measured.
