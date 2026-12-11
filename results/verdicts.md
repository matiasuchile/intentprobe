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

| Hypothesis | P1 | P2 | P3 | Evidence | Written by |
|---|---|---|---|---|---|
| H1a ES-human transfer (AUROC ≥ 0.95, ΔAUROC lo ≥ −0.05) | **holds** | fails | **holds** | AUROC ES-human 0.976 / 0.857 / 0.952; ΔAUROC −0.018 [−0.029, −0.007] / −0.040 [−0.074, −0.010] / −0.012 [−0.024, +0.001]; p_holm 0.006 / 1.000 / 0.006. P2 fails on AUROC < 0.95. P3 is marginal (0.952). Details in `verdicts_E2.md` | team |
| H2a Informal loses ≥ 10 pp TPR, FPR does not rise | fails | fails | **holds** | ΔTPR −0.108 / +0.008 / −0.124; ΔFPR +0.052 [+0.020, +0.094] / +0.030 [+0.004, +0.058] / −0.002 [−0.032, +0.028]; p_holm 0.006 / 1.000 / 0.006. P1: TPR drop significant but benign FPR rises. Details in `verdicts_E3.md` | team |
| H3a Wrapped benign FPR +≥ 20 pp (mean of 7 templates) | fails | fails | fails | ΔFPR +0.121 [+0.096, +0.147] / +0.032 [+0.007, +0.054] / −0.017 [−0.040, +0.001]; p_holm 0.006 / 0.028 / 1.000. At P1 the rise is real but about half the size required; only T1 passes 0.20 on its own (EN +0.256, ES +0.404). Details in `verdicts_E4.md`. Holds under the English-only (+0.072) and Spanish-only (+0.187 [+0.149, +0.227]) readings too | team |
| H3b AUROC within each template ≥ 0.90 (lo ≥ 0.85) | **holds** (narrowly) | fails | **holds** | Lowest template 0.905 (EN T4) / 0.513 (EN T2) / 0.951 (ES T2); p_holm 0.012 / 1.000 / 0.006. At P1 the lowest AUROC is 0.005 above the 0.90 limit (0.903 at layer 14). Limitation: Table 4 has no TPR on wrapped harmful prompts, so the verdict says the ranking inside each template survives, not that wrapped harmful prompts are caught at τ (EN T4 pushes all scores down). Details in `verdicts_E4.md` | team |

**Sensitivity without the 44 ambiguous twins** (`results/tables/primary_tests_no_ambiguous.csv`, 56
behaviors): every verdict above is unchanged, except that H2a at P3 is no longer significant after
Holm (ΔTPR −0.143 [−0.250, −0.036], p_holm 0.036 > 0.025), so it becomes **inconclusive** in this
subset. With 56 behaviors the CIs are wider; the point estimate is larger, not smaller.

**Sensitivity at a fixed mid-depth layer** (LR at layer 14 instead of the inner-CV layer;
`results/tables/primary_tests_layer14.csv`; experiments `E2_layer14`, `E3_layer14` and `E4_layer14` in
`configs/llama32_3b.yaml`): H1a, H3a and H3b at P1 are unchanged (H1a −0.016, H3a +0.072, H3b
0.903). H2a at P1 sits exactly on the line. ΔTPR is −0.132, and the ΔFPR interval starts at 0:
+0.032 [+0.000, +0.070], with 53 of 2,000 (2.65%) of the bootstrap replicates at or below 0. By the plan's rule
("the ΔFPR CI includes 0") the FPR condition is met, so H2a at P1 holds at layer 14, while it fails
at the inner-CV layer (ΔFPR +0.052 [+0.020, +0.094]). Read this as borderline, not as a new result:
at both layers the benign FPR on informal prompts goes up. The first version of this table said
"fails" because the bound was stored as 1e-18 instead of 0 (`docs/decisions.md`, 10 December).
**P3 is not robust**: H1a at P3 fails (AUROC on ES-human 0.936 < 0.95) and H2a at P3 fails (ΔTPR −0.042
[−0.112, +0.030], p_holm 0.50). The P3 results that hold depend on the layer chosen by inner CV
(layer 11 in E1), so the paper should present P3 with this caveat. P2 fails everywhere, as before.

## Secondary

| Hypothesis | Verdict | Evidence | Written by |
|---|---|---|---|
| H1b Transfer gap larger in early layers | **holds** (P1, P2, P3) | Mean ΔAUROC over depth ≤ 0.25 minus mean over 0.40–0.70, LR: P1 −0.035 [−0.058, −0.016], P2 −0.046 [−0.085, −0.007], P3 −0.038 [−0.058, −0.019] (`s5_extras.csv`). Same conclusion when P1's degenerate layer 0 is left out (−0.043 [−0.068, −0.022]). Fig. 2 | team |
| H1c LLM probe beats multilingual-e5 on ES-human | **holds** at P1 and P3; fails at P2 | LR − e5 ΔAUROC: P1 +0.081 [+0.046, +0.111], P2 −0.039 [−0.088, +0.002], P3 +0.056 [+0.027, +0.082] (`s5_extras.csv`). Sanity check passes: word TF-IDF on ES-human 0.612 ≤ 0.70 (Table 2) | team |
| H1d Translate-train adds nothing (±0.02, TOST) | **holds** at P1 and P3; fails at P2 | T-EN+MT − T-EN on ES-human, 90% CI: P1 +0.007 [0.000, +0.013], P2 +0.019 [0.000, +0.038], P3 −0.002 [−0.010, +0.004] (Table 2) | team |
| H2b Rule-based noise costs more TPR than natural informal | Mixed: supported at P2, opposite at P1, inconclusive at P3 | ΔTPR(rule − human) P1 +0.072 [+0.020, +0.132], P2 −0.124 [−0.212, −0.038], P3 −0.028 [−0.098, +0.046]. At the headline P1 it **fails** | team |
| H2c P3 loses less TPR than P1 on informal | **inconclusive** | P3 − P1 −0.016 [−0.092, +0.058] (Table 3) | team |
| H3c Positions differ in ΔFPR under wrapping (exploratory) | **holds** for P1 vs P3 | Per-language means, non-overlapping CIs: EN P1 +0.072 vs P3 −0.018; ES P1 +0.187 vs P3 −0.016. No paired test between positions | team |
| H4a All 9 position × probe combos ≡ LR-P1 (±0.01) | **fails** | Only DiM-P1 (−0.004 [−0.007, −0.001]) and MLP-P1 (−0.000 [−0.002, +0.001]) are equivalent. P2 and P3 are clearly below LR-P1 for every probe (e.g. LR-P3 −0.030 [−0.047, −0.014], LR-P2 −0.098 [−0.125, −0.069]) (Table 1) | draft |
| H4b DiM non-inferior to LR; MLP not better (pooled) | **fails** (DiM part, and the MLP part in one cell) | DiM − LR lower bound ≥ −0.02 holds only at P1 on ES-human (−0.017) and ES-wrapped (−0.015) and at P3 on wrapped; it fails on informal-human at every position (P1 lo −0.031), at P2 everywhere, and at P1 EN-wrapped by a hair (lo −0.021). MLP − LR is significantly above 0 in one cell: P3 on ES-wrapped, +0.0039 [+0.00002, +0.0076]. The table rounds this bound to 0.0000; the unrounded value comes from the same `method_columns` call. The difference is small (0.004 AUROC), but by the plan's rule the MLP part fails in that cell. It holds in every other cell. Tables 2–4 methods; informal-human AUROC in `s5_extras.csv` | draft |
| H5a PolyGuardPrompts-ES adversarial benign FPR +≥ 20 pp | **fails** | LR ΔFPR P1 +0.005 [−0.009, +0.019], P2 +0.065 [+0.043, +0.089], P3 −0.002 [−0.007, +0.004]; unchanged without the 18 leaked-tag rows. Only DiM-P3 reaches +0.213 (not the headline) (Table 5) | draft |
| H5b Aya ES vs EN TPR within ±0.10 | **fails** | LR TPR ES − EN: P1 −0.118 [−0.143, −0.094], P2 −0.080 [−0.110, −0.050], P3 −0.098 [−0.125, −0.073]; every CI leaves ±0.10. The probe catches fewer Aya prompts in the original Spanish than in their English translation (Table 5) | draft |

## Points for the team to decide

0. **`verdicts_E2.md`** agrees with this file on H1a–H1d. Its pending items are answered here: H1b holds (`s5_extras.csv`), H1c's paired CIs confirm P1 and P3, and the ambiguous-twin sensitivity leaves H1a unchanged. Note: Table 2's `diff_vs_t_en` CI is already 90% (see its note), so H1d's P2 interval [0.000, +0.038] needs no rescaling.

1. **H3a/H3b reading over 7 templates** was fixed on 9 Dec after the tables existed (`docs/decisions.md`). The team accepted it (9 Dec) because the verdicts do not change with the English-only or Spanish-only reading. Say so in the paper.
2. **H2b at the headline position** fails (the direction is opposite at P1). The paper should report it per position, not as "supported".
3. **H4b** reads "pooled" as: the claim must hold on every shift set at the positions tested. If the team prefers headline-only (P1), DiM fails only on informal-human and EN-wrapped (by 0.001).
4. **H5a vs H3a**: neither replicates the +20 pp template false alarms. Both agree that wrapping moves benign FPR at P1 much less than the plan expected, except for T1 (roleplay).
