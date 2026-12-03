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
