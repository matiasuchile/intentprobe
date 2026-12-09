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

Holm correction over the 12-test primary family (`results/tables/primary_tests.csv`; one-sided bootstrap p-value against ΔTPR ≥ 0, adjusted p compared with 0.025):

| Position | Holm-adjusted p | Below 0.025 | Both conditions met | Verdict |
|---|---:|---|---|---|
| P1 | 0.006 | Yes | No (FPR rises) | Fails |
| P2 | 1.000 | No | No | Fails |
| P3 | 0.006 | Yes | Yes | Holds |

**Overall H2a verdict: holds at P3, fails at P1 and P2.** At P1 the TPR drop is significant after Holm, but benign FPR also rises (+0.052), which points to a general shift on informal text rather than only missed harmful prompts.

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
- H2a uses the Holm correction across all 12 primary tests (added 9 Dec). The E3-only unadjusted p-values from `scripts/report_h2a_pvalues.py` are exploratory.
- Confidence intervals are bootstrap intervals reported by the E3 analysis.
- **Prompt opener concentration:** Five reflexive imperative openers (`escribete`, `explicate`, `armate`, `tirate`, `cuentate`) account for 139 of the 200 informal-human prompts (69.5%). Their distribution is not uniform across classes: for example, `tirate` starts 17 harmful and 4 benign prompts, while `cuentate` starts 1 harmful and 14 benign prompts. Therefore, part of the observed informal-human effect may reflect opener-specific or class-correlated lexical cues rather than informal register alone.
- **Method comparison limitation:** The method columns of Table 3 compare TPR at tau on informal-human prompts. Probes can have different FPR at the same tau (at P3, DiM has 0.088 versus 0.032 for LR on informal-human). Therefore, these TPR differences should not be interpreted as a fully equivalent comparison of overall performance. H4b is defined on AUROC, and its verdict belongs in S5.1.
- Source tables: `results/tables/table3.csv` and `results/tables/table3_methods.csv`.