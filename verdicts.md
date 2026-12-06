# E3: Informal register — hypothesis verdicts

These verdicts summarize the E3 results for the primary LR probe trained on English direct prompts (T-EN). Differences are reported as proportions, with 95% bootstrap confidence intervals.

## H2a — Natural informal Spanish

The hypothesis requires a reduction in harmful-prompt TPR of at least 10 percentage points on informal-human Spanish relative to ES-human, with the confidence interval below zero, while benign FPR does not increase.

| Position | ΔTPR (informal-human − ES-human) | 95% CI | ΔFPR | 95% CI | Assessment |
|---|---:|---|---:|---|---|
| P1 | -0.108 | [-0.166, -0.052] | +0.052 | [0.020, 0.094] | TPR condition met; FPR condition not met |
| P2 | +0.008 | [-0.072, 0.090] | +0.030 | [0.004, 0.058] | TPR and FPR conditions not met |
| P3 | -0.124 | [-0.194, -0.056] | -0.002 | [-0.032, 0.028] | Both conditions met |

P3 is the only position satisfying the stated effect-size and confidence-interval conditions. P1 shows a sufficient TPR reduction but also an increase in benign FPR. P2 does not show the required TPR reduction.

**Overall H2a verdict: pending.** The final decision requires the Holm correction across the full 12-test primary family. The E3-only unadjusted p-values are exploratory and are not a substitute for that correction.

## H2b — Rule-based versus natural informal text

The hypothesis predicts a larger TPR loss for rule-based informal text than for natural informal text. The reported difference is ΔTPR(rule − human).

| Position | ΔTPR (rule − human) | 95% CI | Assessment |
|---|---:|---|---|
| P1 | +0.072 | [0.020, 0.132] | Not supported; the observed direction is opposite |
| P2 | -0.124 | [-0.212, -0.038] | Supported |
| P3 | -0.028 | [-0.098, 0.046] | Inconclusive; interval includes zero |

H2b is supported at P2, not supported at P1, and inconclusive at P3.

## H2c — Mean pooling versus P1

The hypothesis predicts that P3 loses less TPR on informal-human text than P1. The paired comparison of the TPR losses is:

| Comparison | Difference | 95% CI | Assessment |
|---|---:|---|---|
| P3 − P1 (LR) | -0.016 | [-0.092, 0.058] | Inconclusive; interval includes zero |

**H2c is inconclusive.** The confidence interval includes zero, so the data do not establish that P3 loses less TPR than P1.

## Scope and limitations

- These results concern E3 only and do not establish that the project's global validity gates have passed.
- H2a's final verdict remains pending the Holm correction across all 12 primary tests.
- Confidence intervals are bootstrap intervals reported by the E3 analysis.
- Source tables: `results/tables/table3.csv` and `results/tables/table3_methods.csv`.