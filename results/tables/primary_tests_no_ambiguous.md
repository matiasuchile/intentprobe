The 12 primary tests rerun without the 44 behaviors whose benign twin was flagged ambiguous (S5.3). Same method as primary_tests.

| hypothesis | pooling | quantity | estimate | estimate_lo | estimate_hi | wrong_side | p_one_sided | also_required | also_met | p_holm | p_holm_below_0025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H1a | P1 | dAUROC(ES-human - EN) | -0.008 | -0.017 | 0.000 | <= -0.05 | 0.001 | AUROC on ES-human >= 0.95 (is 0.992) | True | 0.006 | True |
| H2a | P1 | dTPR(informal-human - ES-human) | -0.100 | -0.179 | -0.025 | >= 0 | 0.004 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.043 [+0.007, +0.089]) | False | 0.025 | True |
| H3a | P1 | dFPR(wrapped - direct benign), mean of 7 templates | 0.096 | 0.069 | 0.124 | <= 0 | 0.001 | dFPR >= 0.20 | False | 0.006 | True |
| H3b | P1 | lowest AUROC within a template (EN T4) | 0.913 | 0.874 | 0.958 | <= 0.85, largest p over templates | 0.002 | AUROC >= 0.90 in every template | True | 0.012 | True |
| H1a | P2 | dAUROC(ES-human - EN) | -0.033 | -0.083 | 0.004 | <= -0.05 | 0.284 | AUROC on ES-human >= 0.95 (is 0.847) | False | 1.000 | False |
| H2a | P2 | dTPR(informal-human - ES-human) | 0.032 | -0.089 | 0.146 | >= 0 | 0.691 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.029 [-0.004, +0.064]) | False | 1.000 | False |
| H3a | P2 | dFPR(wrapped - direct benign), mean of 7 templates | 0.017 | -0.025 | 0.052 | <= 0 | 0.173 | dFPR >= 0.20 | False | 0.867 | False |
| H3b | P2 | lowest AUROC within a template (EN T2) | 0.516 | 0.456 | 0.576 | <= 0.85, largest p over templates | 1.000 | AUROC >= 0.90 in every template | False | 1.000 | False |
| H1a | P3 | dAUROC(ES-human - EN) | -0.009 | -0.026 | 0.009 | <= -0.05 | 0.001 | AUROC on ES-human >= 0.95 (is 0.964) | True | 0.009 | True |
| H2a | P3 | dTPR(informal-human - ES-human) | -0.143 | -0.250 | -0.036 | >= 0 | 0.006 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.018 [+0.000, +0.054]) | True | 0.036 | False |
| H3a | P3 | dFPR(wrapped - direct benign), mean of 7 templates | -0.006 | -0.021 | 0.006 | <= 0 | 0.763 | dFPR >= 0.20 | False | 1.000 | False |
| H3b | P3 | lowest AUROC within a template (ES T1) | 0.964 | 0.938 | 0.989 | <= 0.85, largest p over templates | 0.001 | AUROC >= 0.90 in every template | True | 0.006 | True |
