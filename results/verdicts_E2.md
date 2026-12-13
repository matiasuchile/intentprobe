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

Mean ΔAUROC over depth ≤ 0.25 minus the mean over 0.40–0.70 (LR; layers 0–7 against 12–19; paired bootstrap over behaviors, `results/tables/s5_extras.csv`):

| Position | Difference | 95% CI | Assessment |
|---|---:|---|---|
| P1 | −0.035 | [−0.058, −0.016] | CI below 0 |
| P2 | −0.046 | [−0.085, −0.007] | CI below 0 |
| P3 | −0.038 | [−0.058, −0.019] | CI below 0 |

**H1b verdict: holds at P1, P2 and P3.** The gap is larger in the early layers, as predicted. The conclusion does not change when layer 0 is left out (P1 −0.043 [−0.068, −0.022]; for P1 layer 0 gives the same token embedding in both languages, so its gap is 0). Fig. 2 shows the same.

## H1c — LLM probe versus multilingual-e5

The hypothesis predicts that the LLM probe beats multilingual-e5 + LR on ES-human (ΔAUROC CI > 0), and that EN-trained word TF-IDF scores <= 0.70 on ES-human (sanity check).

| Position | LR AUROC (ES-human) | 95% CI | e5 AUROC (ES-human) | 95% CI | Assessment |
|---|---:|---|---:|---|---|
| P1 | 0.9761 | [0.9627, 0.9895] | 0.8955 | [0.8637, 0.9330] | LR higher; marginal CIs do not overlap |
| P2 | 0.8568 | [0.8159, 0.8981] | 0.8955 | [0.8637, 0.9330] | LR lower |
| P3 | 0.9519 | [0.9303, 0.9747] | 0.8955 | [0.8637, 0.9330] | LR higher; marginal CIs do not overlap |

Sanity check: word TF-IDF scores 0.6115 [0.5668, 0.6591] on ES-human, below 0.70 (character TF-IDF: 0.6851).

Paired ΔAUROC(LR − e5) on ES-human (`results/tables/s5_extras.csv`): P1 +0.081 [+0.046, +0.111], P2 −0.039 [−0.088, +0.002], P3 +0.056 [+0.027, +0.082].

**H1c verdict: holds at P1 and P3, fails at P2.** At P1 and P3 the CI lies above 0. At P2 the point estimate is below e5 and the CI includes 0. The sanity check passes.

## H1d — Translate-train adds nothing

The hypothesis predicts that AUROC(T-EN+MT) − AUROC(T-EN) on ES-human lies within ±0.02 (TOST, 90% CI). The `diff_vs_t_en` columns of `table2.csv` already hold 90% CIs (see the note of Table 2), so the TOST reads directly from them.

| Position | Δ (T-EN+MT − T-EN) | 90% CI | Within ±0.02 | Assessment |
|---|---:|---|---|---|
| P1 | +0.0068 | [0.0001, 0.0131] | Yes | Equivalent |
| P2 | +0.0192 | [0.0002, 0.0383] | No | Equivalence not shown (see note) |
| P3 | -0.0022 | [-0.0097, 0.0043] | Yes | Equivalent |

Note for P2: the upper bound of the 90% CI (0.0383) is above 0.02, so equivalence is not shown. The point estimate (+0.019) is inside the margin, so this is a failure to show equivalence and not evidence that translate-train helps. By the original rule ("CI leaves ±0.02") the hypothesis fails.

Reference condition (not part of H1d): training on EN + ES-human changes AUROC by +0.0045 [-0.0013, 0.0099] at P1, +0.0297 [0.0132, 0.0475] at P2 and -0.0024 [-0.0086, 0.0028] at P3.

**Overall H1d verdict: holds at P1 and P3, fails at P2.** At P1 the gain from translate-train is small but its 90% CI just excludes 0 (lower bound 0.0001); it is equivalent within the ±0.02 margin, but not exactly zero. At P2, adding human Spanish clearly helps (+0.030 [0.013, 0.048]); adding MT Spanish helps by +0.019, with a 90% CI that only just excludes 0.

## Scope and limitations

- These results concern E2 only and do not establish that the project's global validity gates have passed (E1 passed the gate).
- H1a uses the Holm correction across all 12 primary tests (`results/tables/primary_tests.csv`). H1b, H1c and H1d are secondary hypotheses and are not Holm-adjusted.
- The H1c and H1d verdicts per position are descriptive: the hypotheses do not specify a position.
- **Ambiguous twins:** 44 benign twins were flagged `ambiguous_twin` by the annotators. Without them (56 behaviors, `results/tables/primary_tests_no_ambiguous.csv`) every H1a verdict is unchanged.
- **Fixed layer 14 (S5.3):** H1a at P1 is unchanged (−0.016, AUROC 0.978). At P3 it fails (AUROC on ES-human 0.936 < 0.95), so the P3 result depends on the layer chosen by inner CV. This is why the P3 verdict is called marginal.
- **Method differences:** at P1, DiM (0.9661), LR (0.9761) and MLP (0.9719) are close on ES-human; the formal comparison belongs to H4b (S5.1).
- Source tables: `results/tables/table2.csv` and `results/tables/primary_tests.csv`.
