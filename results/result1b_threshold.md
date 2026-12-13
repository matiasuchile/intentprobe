# Result 1b: the ranking transfers to Spanish, the threshold does not (exploratory)

**Draft (11 Dec), to be reviewed by the team.** This is not a pre-registered hypothesis. It was
computed on 11 Dec, after the E2 results existed, so the paper must call it exploratory.

Cell: LR, T-EN, layer chosen by inner CV, from `preds/E2.parquet`. τ is each fold's threshold set
to 5% FPR on English benign training prompts (as in every table). Rates are averaged over the 5
split seeds. Differences are paired (Spanish minus English on the same behaviors), with 95% cluster
bootstrap CIs over behaviors (B = 2,000), the same method as `report.contrast`. Script:
`scripts/result1b.py`; output `results/tables/result1b_threshold.csv`.

## Rates at the English τ

| Position | TPR EN | TPR ES-human | ΔTPR (ES − EN) | FPR EN | FPR ES-human | ΔFPR (ES − EN) |
|---|---:|---:|---|---:|---:|---|
| P1 | 0.966 | 0.830 | **−0.136 [−0.184, −0.090]** | 0.042 | 0.054 | +0.012 [−0.002, +0.030] |
| P2 | 0.558 | 0.390 | −0.168 [−0.246, −0.094] | 0.048 | 0.050 | +0.002 [−0.022, +0.030] |
| P3 | 0.760 | 0.574 | −0.186 [−0.246, −0.124] | 0.048 | 0.034 | −0.014 [−0.036, +0.004] |

On machine-translated Spanish (ES-MT) the drop is larger: ΔTPR at P1 −0.178 [−0.240, −0.122],
ΔFPR +0.006 [−0.010, +0.024].

The same pattern holds for the other probes at P1: DiM ΔTPR −0.294 [−0.344, −0.246], MLP −0.142
[−0.190, −0.096], with ΔFPR CIs that include 0 in both. DiM at P3 is the exception: ΔTPR −0.036
[−0.096, +0.026].

**Reading.** At P1, AUROC barely moves (0.994 → 0.976, H1a holds), yet at the English τ the probe
misses 13.6 pp more harmful Spanish prompts. Benign false alarms stay at about 5%. So in Spanish
the harmful scores move down towards τ, while benign scores stay put. The median margin
(score − τ) of harmful prompts at P1 drops from 0.63 (EN) to 0.47 (ES-human); for benign prompts it
is −0.32 vs −0.33 (Fig. 1b).

## Illustration: re-setting τ on Spanish benign prompts

Post hoc, and not a method we can deploy: it uses the Spanish benign test labels. Inside each outer
fold, τ is re-set to the 95th percentile of that fold's ES-human benign scores (about 20 prompts,
so the FPR is only roughly 5%). Script `scripts/result1b_refit_tau.py`.

| Position | TPR ES-human, EN τ | TPR ES-human, τ re-set on ES |
|---|---|---|
| P1 | 0.830 [0.768, 0.882] | 0.900 [0.838, 0.956] |
| P2 | 0.390 [0.320, 0.464] | 0.536 [0.440, 0.680] |
| P3 | 0.574 [0.494, 0.656] | 0.766 [0.630, 0.888] |

At P1 a Spanish threshold recovers about half of the lost detections. This is consistent with the
reading that the information is there and the shift is mainly a matter of calibration. It does not
show that a calibrated threshold would recover everything.

**Correction (12 December).** The "mainly a matter of calibration" reading does not hold at P1. The 0.900
sets τ on the test prompts of each fold. With τ set on the Spanish benign prompts of the *training*
behaviors, TPR at P1 goes only from 0.830 to 0.850, at an FPR of 0.044 (`results/tables/threshold_fixes.csv`).
The English τ already gives about 5% FPR in Spanish, so the harmful scores have moved closer to the
benign ones. At P3 the new τ recovers more (0.574 to 0.658), but not all. The paper uses these numbers,
not the 0.900.

## Figure

`results/figures/fig1b_threshold.pdf`: score − τ for LR P1, EN vs ES-human, by class. Each dot is a
prompt, averaged over the 5 split seeds; the labels give the per-seed rates from the table above
(the share of seed-averaged dots above 0 differs slightly: 97% EN, 89% ES).

## Limitations

- Exploratory and post hoc: chosen after the E2 tables existed, not Holm-corrected.
- One cell (LR, T-EN, selected layer); the layer-14 and no-ambiguous-twin sensitivity runs were not
  repeated for this quantity.
- The re-set τ uses about 20 benign prompts per fold, so its FPR is noisy.
