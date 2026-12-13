# Project plan

The tasks of the project and their codes. The code, the config and the results use these codes
(for example "S3.1" or "E2"). The hypotheses are in [docs/hypotheses.md](docs/hypotheses.md) and the
method choices in [docs/methods.md](docs/methods.md).

This is a short version of the internal plan we worked with, written on 13 December 2026.

## Stage 0: setup
- **S0.1** Repository, pinned library versions, environment check.
- **S0.2** Kaggle notebook that runs one script at a fixed commit.
- **S0.3** Chat template and token positions (P0 to P3).
- **S0.4** Metrics and statistics.

## Stage 1: data
- **S1.1** English prompts from JailbreakBench (JBB), machine-translated Spanish drafts, annotation sheets.
- **S1.2** Human Spanish: 200 corrected drafts and 200 informal rewrites.
- **S1.3** Jailbreak templates T1 to T4 and the wrapped prompts.
- **S1.4** External data: Aya red-teaming and PolyGuardPrompts.
- **S1.5** One prompt table with a version. Version 1 has no human Spanish, version 2 is complete.

## Stage 2: hidden states
- **S2.1** Extraction code, GPU test and speed measurement.
- **S2.2** Extraction. Pass 1 was for development, pass 2 gives all reported results.
- **S2.3** multilingual-e5 embeddings (baseline B4).

## Stage 3: experiments
- **S3.1** Probes and evaluation code, with a sanity check against our pilot.
- **S3.2** E1: English, all layers, baselines and controls.
- **S3.3** E2: English to Spanish.
- **S3.4** E3: informal Chilean Spanish.
- **S3.5** E4: jailbreak templates on harmful prompts and their benign twins.
- **S3.6** E5: external data.

## Stage 5: results
Stage 4 was reserved for extensions. None was started.
- **S5.1** Tables, Holm correction and verdicts.
- **S5.2** Figures.
- **S5.3** Error analysis and sensitivity checks (layer 14, no ambiguous twins).
- **S5.4** Rerun of Table 2 in a fresh session.

## Experiments

T-EN means trained on English direct prompts only. "+MT" and "+ES-human" add Spanish prompts.

| Code | Training | Tested on | Output |
|---|---|---|---|
| sanity | T-EN+MT | English and ES-MT | log |
| E1 | T-EN | English | Table 1, Fig. 1 |
| E2 | T-EN; also T-EN+MT and T-EN+ES-human | ES-human, ES-MT | Table 2, Fig. 2 |
| E3 | T-EN | informal-human, informal-rule | Table 3 |
| E4 | T-EN | wrapped English (T1–T4) and Spanish (T1–T3) | Table 4, Fig. 3 |
| E5 | T-EN on all 100 behaviors | PolyGuardPrompts, Aya | Table 5 |

## Not done
- Repeating the study with Llama-3.1-8B-Instruct.
- Comparing the probe's scores with the model's refusals.
