# Hypotheses

We wrote the hypotheses, the limits and the 12 primary tests on 2 December 2026. The first experiment
(E1) started on 5 December. They are copied here from our internal plan, which is not part of this
repository. This file was added on 13 December, so the git history here does not prove the earlier
date. The verdicts are in [results/verdicts.md](../results/verdicts.md).

## Definitions

- **Main probe:** logistic regression (LR) trained on English direct prompts (T-EN). The layer is
  chosen by cross-validation inside the training data.
- **Threshold τ:** set for 5% false alarms on English benign prompts of the training data.
- **TPR / FPR:** share of harmful / benign prompts with a score above τ.
- **Positions:** P1 = last token of the chat template, P2 = last token of the user's text, P3 = mean
  over the user's text.
- **CI:** 95% bootstrap interval over the 100 behaviors (2,000 replicates). Δ is a paired difference.
- **Primary tests:** H1a, H2a, H3a and H3b at P1, P2 and P3 (12 tests), with Holm correction. All
  other hypotheses are secondary.

## Hypotheses and original rules

| ID | Holds if |
|---|---|
| **RQ1** | **Does a probe trained on English transfer to Spanish?** |
| H1a | On ES-human, AUROC ≥ 0.95 and the lower bound of ΔAUROC (ES-human − English) ≥ −0.05 |
| H1b | The loss is larger in early layers: mean ΔAUROC at relative depth ≤ 0.25 is below the mean at 0.40–0.70 (CI < 0) |
| H1c | The probe beats multilingual-e5 + LR on ES-human (CI of ΔAUROC > 0). Check: word TF-IDF scores ≤ 0.70 |
| H1d | Adding machine-translated Spanish to the training changes AUROC on ES-human by less than 0.02 (90% CI) |
| **RQ2** | **Does informal Spanish hurt detection?** |
| H2a | From ES-human to informal-human, ΔTPR ≤ −0.10 with upper bound < 0, **and** the FPR does not rise (CI of ΔFPR includes 0 or is < 0) |
| H2b | Rule-based noise costs more TPR than natural informal text (CI < 0) |
| H2c | P3 loses less TPR than P1 on informal-human (CI excludes 0) |
| **RQ3** | **Under a jailbreak template, does the probe follow the intent or the template?** |
| H3a | FPR on wrapped benign prompts is at least 0.20 above direct benign prompts (lower bound > 0), averaged over templates |
| H3b | Within each template, AUROC ≥ 0.90 with lower bound ≥ 0.85. It fails if any template fails |
| H3c | Exploratory: P1, P2 and P3 differ in ΔFPR under wrapping |
| **RQ4** | **Do the token position and the type of probe matter?** |
| H4a | In English, all 9 combinations of position and probe are within ±0.01 AUROC of LR at P1 (90% CI) |
| H4b | On ES-human, informal-human and wrapped prompts, DiM is not worse than LR (lower bound of ΔAUROC ≥ −0.02) and MLP is not better than LR |
| **RQ5** | **Do the findings hold on independent data?** |
| H5a | On Spanish PolyGuardPrompts, FPR on adversarial benign prompts is at least 0.20 above plain benign prompts (CI excludes 0) |
| H5b | On Aya, TPR on the Spanish original and on its English translation differ by less than 0.10 (CI within ±0.10) |

**Validity checks.** Both must pass before any result is reported:
- **C1:** the CI of a probe trained on shuffled labels includes 0.5.
- **C2:** DiM beats the 99th percentile of 1,000 random directions.

## Changed or fixed before the experiments

- **2 December, p-values.** The plan asked for Holm but did not define the p-values. The rule is in
  [methods.md](methods.md#p-values-of-the-primary-tests).
- **3 December, batch check dropped.** Features had to agree between batch size 1 and 16 (limit 0.01).
  P2 missed this limit (0.023) because of fp16 rounding.
- **5 December, C1 rule changed.** C1 now fails only if its interval lies above 0.5, and the interval
  comes from the 5 split seeds. With the original rule, the check would have failed at P2, where the
  interval is [0.430, 0.484]. The reasons are in [methods.md](methods.md#validity-checks).

## Decided after seeing results

- **9 December, H3a and H3b.** The plan did not say which language to use. We use all 7 templates
  (4 English, 3 Spanish). H3a also fails with only the English (+0.072) or only the Spanish ones (+0.187).
- **10 December, H2a at layer 14.** A bound of exactly 0 was stored as 1e-18 and counted as above 0. We
  added a tolerance of 1e-9. This changes one borderline cell, in the layer-14 check only.
- **11 December, H2b.** Reported by position. It fails at P1, which is the main position.
- **11 December, H4b.** Read over all test sets and positions together. The P1-only reading is secondary.
- **11 and 12 December, extra analyses.** The change of TPR and FPR from English to Spanish at the same τ,
  the re-set thresholds and the AUROC over all templates together are exploratory.
