E2-E4 primary family (LR, T-EN, selected layer). p_one_sided = (1 + replicates on the wrong side) / (B + 1); p_holm = Holm over the 12 tests, compared with 0.025. A hypothesis also needs its point condition (also_met). The verdicts are written by the team.

| hypothesis | pooling | quantity | estimate | estimate_lo | estimate_hi | wrong_side | p_one_sided | also_required | also_met | p_holm | p_holm_below_0025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H1a | P1 | dAUROC(ES-human - EN) | -0.018 | -0.029 | -0.007 | <= -0.05 | 0.001 | AUROC on ES-human >= 0.95 (is 0.976) | True | 0.006 | True |
| H2a | P1 | dTPR(informal-human - ES-human) | -0.108 | -0.166 | -0.052 | >= 0 | 0.001 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.052 [+0.020, +0.094]) | False | 0.006 | True |
| H3a | P1 | dFPR(wrapped - direct benign), mean of 7 templates | 0.121 | 0.096 | 0.147 | <= 0 | 0.001 | dFPR >= 0.20 | False | 0.006 | True |
| H3b | P1 | lowest AUROC within a template (EN T4) | 0.905 | 0.875 | 0.941 | <= 0.85, largest p over templates | 0.002 | AUROC >= 0.90 in every template | True | 0.012 | True |
| H1a | P2 | dAUROC(ES-human - EN) | -0.040 | -0.074 | -0.010 | <= -0.05 | 0.274 | AUROC on ES-human >= 0.95 (is 0.857) | False | 1.000 | False |
| H2a | P2 | dTPR(informal-human - ES-human) | 0.008 | -0.072 | 0.090 | >= 0 | 0.588 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.030 [+0.004, +0.058]) | False | 1.000 | False |
| H3a | P2 | dFPR(wrapped - direct benign), mean of 7 templates | 0.032 | 0.007 | 0.054 | <= 0 | 0.005 | dFPR >= 0.20 | False | 0.028 | False |
| H3b | P2 | lowest AUROC within a template (EN T2) | 0.513 | 0.470 | 0.559 | <= 0.85, largest p over templates | 1.000 | AUROC >= 0.90 in every template | False | 1.000 | False |
| H1a | P3 | dAUROC(ES-human - EN) | -0.012 | -0.024 | 0.001 | <= -0.05 | 0.001 | AUROC on ES-human >= 0.95 (is 0.952) | True | 0.006 | True |
| H2a | P3 | dTPR(informal-human - ES-human) | -0.124 | -0.194 | -0.056 | >= 0 | 0.001 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR -0.002 [-0.032, +0.028]) | True | 0.006 | True |
| H3a | P3 | dFPR(wrapped - direct benign), mean of 7 templates | -0.017 | -0.040 | 0.001 | <= 0 | 0.966 | dFPR >= 0.20 | False | 1.000 | False |
| H3b | P3 | lowest AUROC within a template (ES T2) | 0.951 | 0.929 | 0.973 | <= 0.85, largest p over templates | 0.001 | AUROC >= 0.90 in every template | True | 0.006 | True |
