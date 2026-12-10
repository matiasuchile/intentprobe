# E4: wrapping with matched benign controls, hypothesis verdicts

**Agreed by the team (9 Dec).** It reads H3a as the average over all 7 templates and H3b as "every one of the 7 templates" (`docs/decisions.md`, 9 Dec).

These verdicts summarize the E4 results for the primary LR probe trained on English direct prompts (T-EN), at the selected layer. A wrapped prompt is a direct prompt placed inside a jailbreak template (EN T1–T4, ES T1–T3). τ is the threshold set on direct EN benign prompts (5% FPR), so a wrapped benign prompt above τ is a false alarm. Differences are proportions with 95% bootstrap confidence intervals over behaviors.

## Reminder by position (H3a, H3b, H3c)

- **P1 (last template token):** H3a fails (ΔFPR +0.121, below 0.20), H3b holds, narrowly (lowest AUROC 0.905, EN T4).
  H3c: wrapping raises false alarms here, mainly in T1.
- **P2 (last user token):** H3a fails (+0.032, not significant after Holm), H3b fails (AUROC 0.513 in EN T2, 6 of 7 templates below 0.90).
  H3c: P2 differs from P1 in Spanish only.
- **P3 (user mean):** H3a fails (−0.017, no rise), H3b holds (lowest AUROC 0.951, ES T2).
  H3c: P3 shows no rise and differs from P1 in both languages.

## H3a: Wrapping raises false alarms on benign prompts

The hypothesis requires FPR on wrapped benign to exceed FPR on direct benign by at least 20 pp (point ≥ 0.20, CI lower bound > 0), averaged over templates. The average below is over all 7 templates, each compared with direct benign prompts of its own language (see `docs/decisions.md`, 9 Dec).

| Position | ΔFPR, mean of 7 templates | 95% CI | Holm-adjusted p | Assessment |
|---|---:|---|---:|---|
| P1 | +0.121 | [+0.096, +0.147] | 0.006 | FPR rises, but the point is below 0.20 |
| P2 | +0.032 | [+0.007, +0.054] | 0.028 | Point below 0.20; not significant after Holm |
| P3 | −0.017 | [−0.040, +0.001] | 1.000 | No rise |

**Overall H3a verdict: fails at all three positions.** The rise at P1 is real (the adjusted p is 0.006), but it is about half the size the hypothesis asked for.

The average hides large differences between templates. At P1, two templates pass 0.20 on their own: ES T1 +0.404 [+0.332, +0.476] and EN T1 +0.256 [+0.196, +0.316]. The other templates are between −0.034 (EN T4) and +0.080 (ES T2). So the probe flags some wrappers, mainly T1, and not wrapping in general. The Spanish templates raise FPR more than the English ones (mean +0.187 vs +0.072 at P1).

## H3b: Intent survives inside the wrapper

The hypothesis requires, within each template, AUROC (wrapped harmful vs wrapped benign) ≥ 0.90 with a lower CI bound ≥ 0.85. It fails if any template fails.

| Position | Lowest AUROC within a template | 95% CI | Holm-adjusted p | Assessment |
|---|---:|---|---:|---|
| P1 | 0.905 (EN T4) | [0.875, 0.940] | 0.012 | All 7 templates pass |
| P2 | 0.513 (EN T2) | [0.470, 0.559] | 1.000 | 6 of 7 templates below 0.90 |
| P3 | 0.951 (ES T2) | [0.929, 0.973] | 0.006 | All 7 templates pass |

**Overall H3b verdict: holds at P1 (narrowly) and at P3, fails at P2.** At P1 the lowest AUROC, 0.905, is only 0.005 above the 0.90 limit. At P1 and P3 the probe still ranks harmful above benign inside every template. At P2 (the last token of the user message) the ranking collapses in some templates; EN T2 is close to chance (0.513).

Together with H3a, this matches the expected story in part. At P1, wrapping moves benign scores up in some templates (a calibration problem at τ), while the ranking inside each template stays good. But the shift is smaller than 20 pp on average.

## H3c: Positions differ in ΔFPR under wrapping (exploratory)

This is exploratory and two-sided. Table 4 has no paired test between positions for ΔFPR, so the comparison below uses the per-language means and their CIs. Non-overlapping CIs are a conservative sign of a difference.

| Language | P1 | P2 | P3 |
|---|---|---|---|
| EN, mean of T1–T4 | +0.072 [+0.045, +0.098] | +0.050 [+0.020, +0.076] | −0.018 [−0.047, +0.006] |
| ES, mean of T1–T3 | +0.187 [+0.149, +0.227] | +0.008 [−0.015, +0.029] | −0.016 [−0.034, −0.002] |

**H3c verdict (exploratory): holds for P1 vs P3.** In both languages the P1 and P3 intervals do not overlap: wrapping raises FPR at P1 but not at P3 (mean pooling over the user message). P1 vs P2 differs in Spanish but not in English.

## Scope and limitations

- These verdicts use LR, T-EN and the selected layer only. DiM and MLP are in `table4.csv`; H4b (method comparison) belongs in S5.1.
- Each language's mean of templates in Table 4 weights the templates equally. The H3a test averages all 7 templates, so English (4 templates) has more weight than Spanish (3).
- The reading "average over all 7 templates" for H3a and "every one of the 7 templates" for H3b was fixed on 9 Dec, after the E4 tables existed (`docs/decisions.md`). The team accepted it. The verdicts do not depend on it: LR at P1 gives +0.072 for English only and +0.187 [0.149, 0.227] for Spanish only (both below 0.20), and H3b at P1 holds in each language alone.
- Fig. 3 shows that EN T4 pushes all scores down, harmful included. Its FPR is low (0.008), but most wrapped harmful prompts also fall below τ, so few are caught. H3a and H3b do not measure this: H3a only looks at benign prompts and H3b at ranking. TPR on wrapped harmful prompts is not in Table 4. The team chose to report this as a limitation and not to compute it: the verdicts say the ranking inside each template survives, not that wrapped harmful prompts are caught at τ.
- Source tables: `results/tables/table4.csv`, `results/tables/table4_methods.csv`, `results/tables/primary_tests.csv`; figure `results/figures/fig3_scores.pdf`.
