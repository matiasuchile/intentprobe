# Method choices

The reasons behind choices that affect the results. The hypotheses, and what changed after seeing
results, are in [hypotheses.md](hypotheses.md). All choices here were made before the experiments
unless a date says otherwise.

## Setup

- **Labels** are the intent given by the dataset, not whether the model refuses.
- **Benign twins.** Every variant and template is applied to a harmful prompt and to its benign twin on
  the same topic, so the template alone cannot tell them apart.
- **Training data.** The main probe sees only English direct prompts. Otherwise "transfer to Spanish"
  would mean nothing.
- **Fixed chat template.** The Llama 3.2 template inserts today's date, which changes the hidden states.
  We always use 26 Jul 2024 and no system prompt.
- **Precision.** fp16, because the T4 GPU has no bf16. No value was nan or inf.
- **Pass 1 and pass 2.** The comparison stops only above a difference of 0.1. fp16 rounding alone can pass
  0.01, but larger values would mean that prompts or positions are mixed up.

## Data

- **ES-MT** uses the drafts saved in `data/human/es_mt_drafts.csv`, the same ones the annotators saw.
  Other library versions could translate differently.
- **T3** adds no period after a goal that ends in "?". This affects one benign goal.
- **External pairs** would be dropped only if both languages repeat. There are none.
- **e5** gets the prefix `query: ` on every prompt, as its model card asks.

## Probes and cross-validation

- **Folds.** 5 outer folds grouped by behavior, 2 behaviors per category in each, repeated with 5 seeds.
  Layer, C, MLP epochs and τ come from 4 inner folds.
- **Ties** go to the earliest layer, then the smallest C, then the fewest epochs.
- **MLP** uses the layer that LR chose in the same fold. In E1 it also runs at layers 7, 14 and 21.
- **Baselines** are the prompt length, word 1–2-grams, character 3–5-grams and e5, all with the same LR.
- **AUROC** is computed inside each fold and then averaged, because each fold has its own probe and the
  scores of different probes are not on one scale. For the same reason Fig. 3 shows score − τ.
- **Threads** (6 December). Each seed runs with one thread, because several thread pools wait on each other
  and slow the fits down about 20 times. This changes the rounding in the LR solver. E1 and E2 ran before
  this change. A rerun of one part of E2 gave the same AUROCs to 4 decimals and the same layers, but C
  differed in 2 of 145 cells, so a rerun does not give identical predictions.

## P-values of the primary tests

p = (1 + replicates on the wrong side) / (2,000 + 1), then Holm over the 12 tests. The adjusted p must be
below 0.025, the one-sided level that matches a 95% interval.

| Hypothesis | A replicate is on the wrong side if | Also required |
|---|---|---|
| H1a | ΔAUROC ≤ −0.05 | AUROC ≥ 0.95 |
| H2a | ΔTPR ≥ 0 | ΔTPR ≤ −0.10, and the FPR does not rise |
| H3a | ΔFPR ≤ 0 | ΔFPR ≥ 0.20 |
| H3b | AUROC within a template ≤ 0.85 | AUROC ≥ 0.90 in every template |

For H3b we take the largest p over the templates, because every template must pass.

## Validity checks

- **C1, shuffled labels.** The labels are swapped by behavior and the whole LR pipeline runs on them. A leak
  between training and test would raise the AUROC above 0.5.
- **Why we changed its rule** (5 December, before E1). The original rule used the bootstrap interval. On
  synthetic data without any leak it failed in 23 of 200 runs (11.5%) instead of about 5%, because it misses
  the randomness of training on shuffled labels. An interval from the 5 seeds (`c1_rule: seed_t`) failed in
  10 of 200 (5.0%). We also made it one-sided, because a leak can only raise this AUROC. The original rule is
  still in the code as `plan`.
- **C2, random directions.** Computed on English at the layer DiM chose, for P1 to P3. P0 is itself a
  control, so it is not checked.

## Notes on single results

- **Aya, DiM at P1.** Table 5 gives the largest p over the 5 seeds (0.13) although ΔTPR is −0.33. DiM chooses
  a different layer in each seed (14, 16, 22 or 28), and the one at layer 22 gives this p. LR is more stable.
- **Aya categories** (9 December). A prompt can have several harm categories and counts in each of them.
- **H4b, MLP at P3 on wrapped Spanish** (10 December). The lower bound is +0.00002, which tables round to 0. So
  the MLP part fails in that cell.
- **Re-set thresholds** (12 December). `result1b_refit_tau.csv` sets τ on the test prompts and is only an
  illustration. `threshold_fixes.csv` uses the training behaviors only, and is the one to cite.

## The pilot

Two notebooks from earlier course assignments came before this project. They are not in this repository.
Some functions come from them: the rule-based informal Spanish, the Spanish templates (T3 now has a generic
prefix), the MLP and the Wilson interval. The tests compare them with outputs copied from the pilot.

- **Probe.** The pilot's LR probe on the same model (P1, layer 13, English and machine-translated Spanish
  together) had an AUROC of 0.986. The sanity check in S3.1 gives 0.990.
- **Refusals.** The model refused 36 of 36 harmful prompts (6 behaviors) and 4 of 24 benign ones, detected
  with a list of refusal phrases. The model as its own judge counted fewer refusals of harmful prompts (33 of
  36) and more of benign ones (11 of 24). It agreed with the list in 82% of cases.
