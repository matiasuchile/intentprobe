# E2: English → Spanish transfer — hypothesis verdicts

These verdicts summarize the E2 results for the primary LR probe trained on English direct prompts (T-EN) and evaluated zero-shot on ES-human. Differences are paired differences on the same behaviors, with 95% cluster-bootstrap confidence intervals.

## H1a — Zero-shot transfer to ES-human

The hypothesis requires AUROC >= 0.95 on ES-human and a lower CI bound of ΔAUROC(ES-human − EN) >= −0.05. It is falsified if either condition fails.

| Position | AUROC ES-human | 95% CI | ΔAUROC (ES-human − EN) | 95% CI | Assessment |
|---|---:|---|---:|---|---|
| P1 | 0.9761 | [0.9627, 0.9895] | -0.0182 | [-0.0289, -0.0072] | Both conditions met |
| P2 | 0.8568 | [0.8159, 0.8981] | -0.0397 | [-0.0738, -0.0102] | Both conditions fail (AUROC < 0.95; lower bound < −0.05) |
| P3 | 0.9519 | [0.9303, 0.9747] | -0.0121 | [-0.0243, 0.0014] | Both conditions met, but AUROC is barely above 0.95 |

Holm correction over the 12-test primary family (`results/tables/primary_tests.csv`; one-sided bootstrap p-value against a drop of 0.05 or more, adjusted p compared with 0.025):

| Position | Holm-adjusted p | Below 0.025 | Both conditions met | Verdict |
|---|---:|---|---|---|
| P1 | 0.006 | Yes | Yes | Holds |
| P2 | 1.000 | No | No | Fails |
| P3 | 0.006 | Yes | Yes | Holds (marginal) |

**Overall H1a verdict: holds at P1 and P3, fails at P2.** At P2 the probe is weak already in English (AUROC 0.897), so the failure comes from the position, not from the language shift. At P3 the AUROC condition is met only by the point estimate (0.9519 vs 0.95); the CI lower bound is 0.9303, so this should be described as marginal.

## H1b — Larger transfer gap in early layers

The hypothesis predicts that the mean ΔAUROC over relative depth <= 0.25 is below the mean over 0.40–0.70, with the CI of the difference below 0.

**Status: pending.** `table2.csv` only contains the headline layer. The test needs the per-layer predictions in `preds/E2.parquet` (the data behind Fig. 2). With relative depth = layer / 28, the early window is layers 0–7 and the middle window is layers 12–19. Qualitatively, Fig. 2 shows ΔAUROC of about −0.02 at P1 and P3 from about 40% depth on, and a larger gap only in the first layers, which is the predicted direction. No verdict until the paired bootstrap of the difference between windows is computed.

## H1c — LLM probe versus multilingual-e5

The hypothesis predicts that the LLM probe beats multilingual-e5 + LR on ES-human (ΔAUROC CI > 0), and that EN-trained word TF-IDF scores <= 0.70 on ES-human (sanity check).

| Position | LR AUROC (ES-human) | 95% CI | e5 AUROC (ES-human) | 95% CI | Assessment |
|---|---:|---|---:|---|---|
| P1 | 0.9761 | [0.9627, 0.9895] | 0.8955 | [0.8637, 0.9330] | LR higher; marginal CIs do not overlap |
| P2 | 0.8568 | [0.8159, 0.8981] | 0.8955 | [0.8637, 0.9330] | LR lower |
| P3 | 0.9519 | [0.9303, 0.9747] | 0.8955 | [0.8637, 0.9330] | LR higher; marginal CIs do not overlap |

Sanity check: word TF-IDF scores 0.6115 [0.5668, 0.6591] on ES-human, below 0.70 (character TF-IDF: 0.6851).

**Provisional verdict: holds at P1 and P3, fails at P2.** The paired ΔAUROC(LR − e5) with its CI is not in `table2.csv`, so the P1 and P3 verdicts are based on non-overlapping marginal intervals and must be confirmed with the paired bootstrap. At P2 the point estimate is below e5, so the hypothesis does not hold there.

## H1d — Translate-train adds nothing

The hypothesis predicts that AUROC(T-EN+MT) − AUROC(T-EN) on ES-human lies within ±0.02 (TOST, 90% CI). `table2.csv` reports 95% CIs, which are wider than 90% CIs, so a 95% interval inside ±0.02 is sufficient evidence of equivalence.

| Position | Δ (T-EN+MT − T-EN) | 95% CI | Within ±0.02 | Assessment |
|---|---:|---|---|---|
| P1 | +0.0068 | [0.0001, 0.0131] | Yes | Equivalent |
| P2 | +0.0192 | [0.0002, 0.0383] | No | Not equivalent (see note) |
| P3 | -0.0022 | [-0.0097, 0.0043] | Yes | Equivalent |

Note for P2: the upper bound of the 95% CI (0.0383) is above 0.02. Scaling the interval to 90% (normal approximation) gives about [0.003, 0.035], which still exceeds the margin. The exact 90% interval should be recomputed from the predictions before freezing.

Reference condition (not part of H1d): training on EN + ES-human changes AUROC by +0.0045 [-0.0013, 0.0099] at P1, +0.0297 [0.0132, 0.0475] at P2 and -0.0024 [-0.0086, 0.0028] at P3.

**Overall H1d verdict: holds at P1 and P3, fails at P2.** At P1 the gain from translate-train is small but its 95% CI just excludes 0 (lower bound 0.0001); it is equivalent within the ±0.02 margin, but not exactly zero. At P2, adding Spanish data does help (+0.02 with MT, +0.03 with human Spanish).

## Scope and limitations

- These results concern E2 only and do not establish that the project's global validity gates have passed (E1 passed the gate).
- H1a uses the Holm correction across all 12 primary tests (`results/tables/primary_tests.csv`). H1b, H1c and H1d are secondary hypotheses and are not Holm-adjusted.
- The H1c and H1d verdicts per position are descriptive: the hypotheses do not specify a position.
- **Ambiguous twins:** 44 benign twins were flagged `ambiguous_twin` by the annotators. The sensitivity analysis without them (S5.3) is still pending and could change the AUROC values slightly.
- **Method differences:** at P1, DiM (0.9661), LR (0.9761) and MLP (0.9719) are close on ES-human; the formal comparison belongs to H4b (S5.1).
- Source tables: `results/tables/table2.csv` and `results/tables/primary_tests.csv`.
