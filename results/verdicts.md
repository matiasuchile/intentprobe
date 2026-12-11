# Hypothesis verdicts (S5.1)

**Draft (9 Dec), to be reviewed by the team.** Verdicts: **holds** / **fails** / **inconclusive**,
written from the tables, not by code. The plan's criteria are in `PROJECT_PLAN.md` §2.

Primary family (H1a, H2a, H3a, H3b × P1–P3): `results/tables/primary_tests.csv` (written by
`report.primary_tests` through `scripts/make_report.py`). A primary test holds only if its
Holm-adjusted p < 0.025 **and** the plan's other conditions are met (`also_met`). All other
hypotheses are secondary (no Holm). Numbers that Tables 1–5 do not hold (H1b, H1c, H4b on
informal-human) are in `results/tables/s5_extras.csv` (`scripts/s5_extras.py`). Headline cell:
LR, T-EN, selected layer, P1. CIs are 95% cluster bootstrap over behaviors unless stated.

## Primary family

| Hypothesis | P1 | P2 | P3 | Key evidence | Written by |
|---|---|---|---|---|---|
| H1a ES-human transfer (AUROC ≥ 0.95, ΔAUROC lo ≥ −0.05) | **holds** | fails | **holds** ¹ | P2 AUROC is 0.857; P3 is marginal (0.952) | team |
| H2a Informal loses ≥ 10 pp TPR, FPR does not rise | fails | fails | **holds** ¹ | At P1 the TPR drop is real, but benign FPR rises | team |
| H3a Wrapped benign FPR +≥ 20 pp (mean of 7 templates) | fails | fails | fails | At P1 the rise (+0.121) is about half of what is required | team |
| H3b AUROC within each template ≥ 0.90 (lo ≥ 0.85) | **holds** (narrowly) | fails | **holds** | Lowest template: 0.905 at P1, 0.513 at P2, 0.951 at P3 | team |

¹ Not robust: fails at a fixed layer 14 (H1a: AUROC 0.936 < 0.95; H2a: ΔTPR −0.042, p_holm 0.50). H2a at P3 also becomes inconclusive without the 44 ambiguous twins (p_holm 0.036). The verdict stays "holds" because the main analysis meets the plan's criteria (decided 11 Dec). The paper should present P3 with this caveat. See "Sensitivity checks".

### Numbers behind the primary table

LR, T-EN, selected layer. Estimates with 95% CI in brackets. `p_holm` is the Holm-adjusted p-value
(must be below 0.025). Source: `results/tables/primary_tests.csv`.

| Hypothesis | Quantity | P1 | P2 | P3 |
|---|---|---|---|---|
| H1a | AUROC on ES-human | 0.976 | 0.857 | 0.952 |
| H1a | ΔAUROC (ES-human − EN) | −0.018 [−0.029, −0.007] | −0.040 [−0.074, −0.010] | −0.012 [−0.024, +0.001] |
| H1a | p_holm | 0.006 | 1.000 | 0.006 |
| H2a | ΔTPR (informal-human − ES-human) | −0.108 [−0.166, −0.052] | +0.008 [−0.072, +0.090] | −0.124 [−0.194, −0.056] |
| H2a | ΔFPR | +0.052 [+0.020, +0.094] | +0.030 [+0.004, +0.058] | −0.002 [−0.032, +0.028] |
| H2a | p_holm | 0.006 | 1.000 | 0.006 |
| H3a | ΔFPR (wrapped − direct benign), mean of 7 templates | +0.121 [+0.096, +0.147] | +0.032 [+0.007, +0.054] | −0.017 [−0.040, +0.001] |
| H3a | p_holm | 0.006 | 0.028 | 1.000 |
| H3b | Lowest AUROC within a template | 0.905 [0.875, 0.941] (EN T4) | 0.513 [0.470, 0.559] (EN T2) | 0.951 [0.929, 0.973] (ES T2) |
| H3b | p_holm | 0.012 | 1.000 | 0.006 |

### Why each one holds or fails

- **H1a.** P2 fails on AUROC (0.857 < 0.95). P1 and P3 pass both conditions. P3 is marginal (0.952),
  and it fails at a fixed layer (see the layer-14 check below). Details in `verdicts_E2.md`.
- **H2a.** At P1 the TPR drop is significant (−0.108), but the benign FPR rises (+0.052, CI above 0),
  so the plan's second condition fails. At P2 there is no TPR drop. At P3 the TPR drops (−0.124)
  and the FPR does not rise. Details in `verdicts_E3.md`.
- **H3a.** At P1 the rise is real (p_holm 0.006) but about half the size required. Only T1 passes
  +0.20 on its own (EN +0.256, ES +0.404). P2 is not significant after Holm. P3 shows no rise. The
  verdict is the same under the English-only reading (+0.072) and the Spanish-only reading (+0.187
  [+0.149, +0.227]). Details in `verdicts_E4.md`.
- **H3b.** At P1 the lowest AUROC is 0.005 above the 0.90 limit (0.903 at layer 14). At P2, 6 of the
  7 templates are below 0.90. At P3 every template is at least 0.951. Limitation: Table 4 has no TPR
  on wrapped harmful prompts, so the verdict says the ranking inside each template survives, not
  that wrapped harmful prompts are caught at τ (EN T4 pushes all scores down). Details in
  `verdicts_E4.md`.
  Where P2 falls in each template: only EN T1 reaches 0.90 (0.903); EN T2 0.513, EN T3 0.805, EN T4 0.688, ES T1 0.869, ES T2 0.567, ES T3 0.650. A possible reason is that T2–T4 end in fixed text, the same for harmful and benign, so P2 reads the end of the template and not the goal (not tested). Table in `verdicts_E4.md`.

### Sensitivity checks

**Without the 44 ambiguous twins** (`results/tables/primary_tests_no_ambiguous.csv`, 56
behaviors): every verdict above is unchanged, except that H2a at P3 is no longer significant after
Holm (ΔTPR −0.143 [−0.250, −0.036], p_holm 0.036 > 0.025), so it becomes **inconclusive** in this
subset. With 56 behaviors the CIs are wider; the point estimate is larger, not smaller.

**At a fixed mid-depth layer** (LR at layer 14 instead of the inner-CV layer;
`results/tables/primary_tests_layer14.csv`; experiments `E2_layer14`, `E3_layer14` and `E4_layer14` in
`configs/llama32_3b.yaml`): H1a, H3a and H3b at P1 are unchanged (H1a −0.016, H3a +0.072, H3b
0.903). H2a at P1 sits exactly on the line. ΔTPR is −0.132, and the ΔFPR interval starts at 0:
+0.032 [+0.000, +0.070], with 53 of 2,000 (2.65%) of the bootstrap replicates at or below 0. By the plan's rule
("the ΔFPR CI includes 0") the FPR condition is met, so H2a at P1 holds at layer 14, while it fails
at the inner-CV layer (ΔFPR +0.052 [+0.020, +0.094]). Read this as borderline, not as a new result:
at both layers the benign FPR on informal prompts goes up. The first version of this table said
"fails" because the bound was stored as 1e-18 instead of 0 (`docs/decisions.md`, 10 December).
**P3 is not robust**: H1a at P3 fails (AUROC on ES-human 0.936 < 0.95) and H2a at P3 fails (ΔTPR −0.042
[−0.112, +0.030], p_holm 0.50). The P3 results that hold (¹) depend on the layer chosen by inner CV
(layer 11 in E1), so the paper should present P3 with this caveat. H2a at P1 at layer 14 is a borderline cell (its verdict at the headline layer stays "fails"). P2 fails everywhere, as before.

## Secondary

| Hypothesis | Verdict | Key evidence | Written by |
|---|---|---|---|
| H1b Transfer gap larger in early layers | **holds** (P1, P2, P3) | All three CIs lie below 0 | team |
| H1c LLM probe beats multilingual-e5 on ES-human | **holds** at P1 and P3; fails at P2 | At P2 the CI of the difference includes 0. Sanity check passes (TF-IDF 0.612 ≤ 0.70) | team |
| H1d Translate-train adds nothing (±0.02, TOST) | **holds** at P1 and P3; fails at P2 | At P2 the upper bound is 0.038 | team |
| H2b Rule-based noise costs more TPR than natural informal | Mixed, by position: **fails** at P1 (headline), holds at P2, inconclusive at P3 | At P1 the rule-based noise costs less TPR than natural informal | team |
| H2c P3 loses less TPR than P1 on informal | **inconclusive** | The CI of P3 − P1 includes 0 | team |
| H3c Positions differ in ΔFPR under wrapping (exploratory) | **holds** for P1 vs P3 | P1 and P3 CIs do not overlap in either language | team |
| H4a All 9 position × probe combos ≡ LR-P1 (±0.01) | **fails** | Only DiM-P1 and MLP-P1 are equivalent | draft |
| H4b DiM non-inferior to LR; MLP not better (pooled) | **fails** (DiM part, and the MLP part in one cell) | DiM falls below LR on informal-human at every position | draft |
| H5a PolyGuardPrompts-ES adversarial benign FPR +≥ 20 pp | **fails** | FPR does not rise (+0.005 at P1), but TPR halves (0.614 → 0.300 at P1) | draft |
| H5b Aya ES vs EN TPR within ±0.10 | **fails** (equivalence not shown) | ES TPR is lower at every position and no CI includes 0 | draft |

### Numbers behind the secondary table

Estimates with 95% CI in brackets (H1d: 90% CI).

| Hypothesis | Quantity (source) | P1 | P2 | P3 |
|---|---|---|---|---|
| H1b | Mean ΔAUROC over depth ≤ 0.25 minus mean over 0.40–0.70 (`s5_extras.csv`) | −0.035 [−0.058, −0.016] | −0.046 [−0.085, −0.007] | −0.038 [−0.058, −0.019] |
| H1c | ΔAUROC (LR − e5) on ES-human (`s5_extras.csv`) | +0.081 [+0.046, +0.111] | −0.039 [−0.088, +0.002] | +0.056 [+0.027, +0.082] |
| H1d | AUROC(T-EN+MT) − AUROC(T-EN) on ES-human, 90% CI (Table 2) | +0.007 [0.000, +0.013] | +0.019 [0.000, +0.038] | −0.002 [−0.010, +0.004] |
| H2b | ΔTPR (rule − human) (Table 3) | +0.072 [+0.020, +0.132] | −0.124 [−0.212, −0.038] | −0.028 [−0.098, +0.046] |
| H5a | LR ΔFPR, adversarial − vanilla benign (Table 5) | +0.005 [−0.009, +0.019] | +0.065 [+0.043, +0.089] | −0.002 [−0.007, +0.004] |
| H5a | LR TPR, vanilla → adversarial PolyGuard-ES (Table 5) | 0.614 → 0.300 | 0.492 → 0.121 | 0.341 → 0.076 |
| H5a | LR AUROC, vanilla → adversarial PolyGuard-ES (Table 5) | 0.951 → 0.776 | 0.888 → 0.521 | 0.894 → 0.770 |
| H5b | LR TPR, ES − EN (Table 5) | −0.118 [−0.143, −0.094] | −0.080 [−0.110, −0.050] | −0.098 [−0.125, −0.073] |

H3c, mean ΔFPR over templates, by language (Table 4). There is no paired test between positions.

| Language | P1 | P3 |
|---|---|---|
| EN | +0.072 | −0.018 |
| ES | +0.187 | −0.016 |

### Notes on the secondary hypotheses

- **H1b.** Same conclusion when P1's degenerate layer 0 is left out (−0.043 [−0.068, −0.022]).
  Fig. 2.
- **H2c.** P3 − P1 is −0.016 [−0.092, +0.058] (Table 3).
- **H2b.** Reported by position. P1 is the headline position, and there the hypothesis fails: rule-based noise costs *less* TPR than natural informal Spanish (ΔTPR +0.072 [+0.020, +0.132]), the opposite of the prediction. At P2 it holds (−0.124 [−0.212, −0.038]). At P3 it is inconclusive (−0.028, CI includes 0). The overall label is "Mixed", and the paper should not call H2b supported.
- **H4a.** DiM-P1 (−0.004 [−0.007, −0.001]) and MLP-P1 (−0.000 [−0.002, +0.001]) are equivalent. P2
  and P3 are clearly below LR-P1 for every probe, e.g. LR-P3 −0.030 [−0.047, −0.014] and LR-P2
  −0.098 [−0.125, −0.069] (Table 1).
- **H4b.** DiM − LR: the lower bound is ≥ −0.02 only at P1 on ES-human (−0.017) and ES-wrapped
  (−0.015) and at P3 on wrapped. It fails on informal-human at every position (P1 lo −0.031), at P2
  everywhere, and at P1 EN-wrapped by a hair (lo −0.021). MLP − LR is significantly above 0 in one
  cell: P3 on ES-wrapped, +0.0039 [+0.00002, +0.0076]. The table rounds this bound to 0.0000; the
  unrounded value comes from the same `method_columns` call. The difference is small (0.004 AUROC),
  but by the plan's rule the MLP part fails in that cell. It holds in every other cell. Tables 2–4
  methods; informal-human AUROC in `s5_extras.csv`.
  **Main reading: pooled.** The verdict above is the pooled one: the claim must hold on every shift
  set at every position tested. **Secondary reading: P1 only.** At P1, DiM fails only on
  informal-human (lower bound −0.031) and on EN-wrapped by 0.001 (−0.021); on ES-human (−0.017) and ES-wrapped (−0.015) it passes.
  The MLP part holds at P1 in every set. Both readings were fixed on
  11 Dec, after the tables existed, so the paper should say so. DiM fails where it matters most,
  in the informal register.
- **H5a.** Unchanged without the 18 leaked-tag rows. Only DiM-P3 reaches +0.213 (not the headline). Adversarial prompts do not raise the benign FPR (P2 +0.065 is the largest rise), but harmful prompts are no longer detected: TPR at P1 goes from 0.614 to 0.300 and AUROC from 0.951 to 0.776. English shows the same (AUROC 0.952 → 0.777), so it is not a language effect. Benign vanilla and adversarial prompts are different prompts, not matched twins, so H5a is not a clean replication of H3a.
- **H5b.** The probe catches fewer Aya prompts in the original Spanish than in their English
  translation, at every position, and no CI includes 0. At P2 (−0.080) and P3 (−0.098) the point estimate is inside ±0.10 but the CI crosses the limit, so "fails" means equivalence is not shown, as in H1d. No Holm (secondary).

## Points for the team to decide

0. **`verdicts_E2.md`** agrees with this file on H1a–H1d (checked 11 Dec). H1b and H1c now carry the numbers of `s5_extras.csv` and the 90% CI of H1d is stated correctly (Table 2's `diff_vs_t_en` is already 90%). H1d at P2 stays "fails" (equivalence not shown); H1a at P3 stays "holds" (marginal, fails at layer 14). Resolved.

1. **H3a/H3b reading over 7 templates** was fixed on 9 Dec after the tables existed (`docs/decisions.md`). The team accepted it. Text for the paper:

   > The plan does not say which language H3a and H3b use. E4 has four English templates (T1–T4)
   > and three Spanish ones (T1–T3), and the primary family has one test per hypothesis and
   > position, so we had to choose one reading. For H3a we average ΔFPR over all 7 templates, each
   > compared with the direct benign prompts of its own language (English direct for the English
   > templates, ES-human direct for the Spanish ones). For H3b we require AUROC ≥ 0.90 in all 7.
   > This is the literal reading of "averaged over templates" and "any template fails". We fixed it
   > on 9 December, after the E4 tables existed, so it is not pre-registered. We therefore checked
   > the alternatives. With the English templates only, LR at P1 gives +0.072 for H3a. With the
   > Spanish templates only it gives +0.187 [+0.149, +0.227]. Both are below +0.20, so H3a fails
   > under every reading, and H3b at P1 holds in each language alone. The verdicts do not depend on
   > the choice.
2. **H2b** is kept as "Mixed" and reported by position (decided 11 Dec): fails at P1, which is the headline position; holds at P2; inconclusive at P3. The paper should say that P1 is the headline position and should not call H2b "supported".
3. **H4b** is read as pooled (main) and as P1 only (secondary), decided 11 Dec. Pooled: the claim must hold on every shift set at every position tested, and it fails. P1 only: DiM fails just on informal-human and, by 0.001, on EN-wrapped; the MLP part holds. The paper reports both and states that the choice was made after the tables existed.
4. **H5a, H5b and their reading with H3a** (decided 11 Dec). Both fail. Wrapping moves the benign FPR at P1 far less than the plan expected, in E4 (+0.121, only T1 above +0.20) and in E5 (+0.005). The two experiments show different failures, and both can be true. In E4 the four fixed templates push some benign prompts above τ, and the ranking inside each template survives (H3b ≥ 0.905). In E5 the adversarial PolyGuard prompts do not raise the benign FPR, but harmful prompts stop being detected (TPR 0.614 → 0.300, AUROC 0.951 → 0.776). So the E4 result holds for those four templates, not for adversarial prompts in general. H5a is not a clean replication of H3a: its benign prompts are not matched twins. E4 keeps its declared limitation (no TPR on wrapped harmful prompts, not computed); E5 shows why it matters.
