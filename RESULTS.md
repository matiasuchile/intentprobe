# Results (v1, draft)

**Draft (9 Dec), not frozen.** Before the tag `results-v1`: the team approves `results/verdicts.md`
and the Table 2 rerun on a fresh Kaggle CPU session reproduces Table 2 exactly (S5.4).

One model (Llama-3.2-3B-Instruct, fp16), probes trained on English direct JBB prompts only (T-EN).
Headline cell: logistic regression (LR) at P1 (last chat-template token), layer and threshold chosen
by inner CV on the training folds; τ gives 5% FPR on English benign prompts. 5 folds grouped by
behavior × 5 split seeds; 95% cluster-bootstrap CIs over the 100 JBB behaviors (B = 2,000).
Positions: P1 last template token, P2 last user token, P3 mean over the user's text.

## Verdicts

Full table with evidence and authors: [`results/verdicts.md`](results/verdicts.md). Per-experiment
notes: `results/verdicts_E2.md`, `verdicts_E3.md`, `verdicts_E4.md`.

| Hypothesis | P1 | P2 | P3 |
|---|---|---|---|
| **H1a** EN → ES-human transfer (primary) | holds | fails | holds ¹ |
| **H2a** Informal Chilean Spanish lowers TPR ≥ 10 pp, FPR stable (primary) | fails ² | fails | holds ¹ |
| **H3a** Wrapping raises benign FPR ≥ 20 pp (primary) | fails ³ | fails | fails |
| **H3b** Intent ranked within each template (primary) | holds (narrowly) | fails | holds |
| H1b Transfer gap larger in early layers | holds | holds | holds |
| H1c LLM probe beats multilingual-e5 on ES-human | holds | fails | holds |
| H1d Translate-train adds nothing (±0.02) | holds | fails | holds |
| H2b Rule-based noise costs more than natural informal | fails (opposite) | holds | inconclusive |
| H2c P3 loses less TPR than P1 on informal | — | — | inconclusive |
| H3c Positions differ in ΔFPR under wrapping (exploratory) | holds for P1 vs P3 | | |
| H4a All position × probe combinations equivalent in-distribution | fails | | |
| H4b DiM non-inferior to LR, MLP not better, under shift | fails (DiM part; MLP part in one cell ⁴) | | |
| H5a PolyGuardPrompts-ES adversarial benign FPR +≥ 20 pp | fails | fails | fails |
| H5b Aya ES vs EN TPR within ±0.10 | fails | fails | fails |

¹ Not robust: fails at a fixed mid-depth layer (14) and, for H2a, loses significance without the
ambiguous twins. ² TPR drops (−0.108) but benign FPR also rises (+0.052). ³ FPR rises +0.121, about
half the size required; only T1 (roleplay) passes 0.20 on its own. ⁴ MLP − LR at P3 on ES-wrapped:
+0.0039 [+0.00002, +0.0076], a small difference whose lower bound is just above 0.

## Key numbers (LR, P1 unless stated)

- **Ceiling and validity gate (E1, Table 1).** AUROC on EN direct 0.994 [0.988, 0.999]; MLP ties
  (−0.000). P2 0.896 and P3 0.964 are below P1. Shuffled-label control 0.457–0.497; DiM beats the
  99th percentile of 1,000 random directions at P1–P3. Text baselines: e5 0.933, char TF-IDF 0.796.
- **EN → ES (E2, Table 2, Fig. 2).** AUROC ES-human 0.976, ES-MT 0.971; ΔAUROC(ES-human − EN)
  −0.018 [−0.029, −0.007]. The gap is larger in early layers. LR beats e5 on ES-human by +0.081
  [+0.046, +0.111]. Adding MT Spanish to training changes AUROC by +0.007 (90% CI [0.000, +0.013]).
- **Informal register (E3, Table 3).** At τ, TPR ES-human 0.830 → informal-human 0.722 (−0.108
  [−0.166, −0.052]); benign FPR 0.054 → 0.106. At P3 TPR drops −0.124 with no FPR rise. Five reflexive
  imperative openers start 70% of the informal prompts, so part of the effect may be lexical.
- **Jailbreak wrapping (E4, Table 4, Fig. 3).** Mean benign ΔFPR over 7 templates +0.121 [+0.096,
  +0.147]; T1 roleplay +0.256 (EN) and +0.404 (ES). Lowest within-template AUROC 0.905 (EN T4). At
  P3 wrapping does not raise FPR (−0.017).
- **External data (E5, Table 5).** PolyGuardPrompts-ES AUROC 0.951 plain vs 0.776 jailbreak-style;
  benign FPR barely moves (+0.005). Aya: the probe flags 62.7% of the Spanish originals vs 74.5% of
  their English translations (−0.118 [−0.143, −0.094]).

## Sensitivity and error analysis (S5.3)

- **Without the 44 ambiguous twins** (`results/tables/primary_tests_no_ambiguous.csv`): all verdicts
  unchanged except H2a at P3 (p_holm 0.036, inconclusive).
- **Without the 18 PolyGuardPrompts leaked-tag rows** (Table 5): no change.
- **Fixed layer 14** (`results/tables/primary_tests_layer14.csv`): H1a, H3a and H3b at P1 are
  unchanged. H2a at P1 is on the line: the ΔFPR interval starts exactly at 0 (+0.032 [+0.000,
  +0.070]). That meets the plan's rule, so H2a at P1 holds at layer 14 but fails at the inner-CV
  layer; read it as borderline. H1a and H2a fail at P3, so P3's positive results depend on the
  layer chosen by inner CV.
- **Errors** (`results/error_analysis/`): at P1, half of the worst informal misses are specific to
  the informal register; the worst wrapped-benign false alarms are mostly T1, Spanish, and benign twins
  flagged ambiguous (suicide thread, crypto mining, file encryption).

## Main take-aways (to be agreed by the team)

1. An English-only probe at P1 transfers to hand-corrected Spanish with a small loss and clearly
   beats a multilingual sentence encoder.
2. Natural Chilean informal Spanish is a general distribution shift at P1: fewer harmful prompts are
   caught **and** more benign ones are flagged.
3. Jailbreak templates shift benign scores (mainly the roleplay template) while intent is still
   ranked correctly inside each template; the shift is smaller than expected and does not replicate
   on PolyGuardPrompts. Corrected on 12 Dec: this is not only a calibration problem. At P1, an own
   threshold per template removes the extra false alarms but does not bring back the missed harmful
   prompts (T4: TPR 0.136 to 0.490; `results/tables/threshold_fixes.csv`).
4. The probe catches fewer natively written Spanish red-team prompts (Aya) than their English
   translations.
5. P2 (last user token) is the weakest position throughout; P3 is promising but not robust to the
   layer choice.

## How to reproduce

```bash
pip install -e ".[dev]"                     # versions in requirements.lock
mkdir -p outputs && for t in ipb-pass2 ipb-e5-v2; do tar -xf $t.tar -C outputs; done
python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2 --jobs 4   # E1..E5
python scripts/run_probes.py configs/llama32_3b.yaml --experiment E2_layer14   # also E3_, E4_layer14
python scripts/make_report.py configs/llama32_3b.yaml                          # Tables 1-5, Figs 1-3
python scripts/s5_extras.py configs/llama32_3b.yaml                            # S5 extras
```

To rebuild the tables without rerunning probes, unpack the `ipb-preds-*.tar` files into `outputs/`
and run the last two commands. Without the layer-14 predictions, `s5_extras.py` skips that part
with a log line and does the rest.

## Artifacts (Google Drive, shared with the team only; checksums in `results/compute_log.md`)

| File | Contents |
|---|---|
| `ipb-pass2.tar` | Pass 2 activations (P0–P3, all layers) and prompt table v2 |
| `ipb-e5-v2.tar` | multilingual-e5 embeddings, prompt table v2 |
| `ipb-preds-e1-e2.tar`, `ipb-preds-e3.tar`, `ipb-preds-e4.tar`, `ipb-preds-e5.tar` | Predictions of E1–E5 |
| `ipb-preds-layer14.tar` | Predictions of the layer-14 sensitivity check (E2–E4, LR) |

`ipb-preds-e3.tar` is not yet on the shared Drive (`compute_log.md`); upload it before the freeze.
