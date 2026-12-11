The 12 primary tests with LR at a fixed mid-depth layer (14 of 28) instead of the layer chosen by inner CV (S5.3; experiments E2_layer14, E3_layer14, E4_layer14).

| hypothesis | pooling | quantity | estimate | estimate_lo | estimate_hi | wrong_side | p_one_sided | also_required | also_met | p_holm | p_holm_below_0025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H1a | P1 | dAUROC(ES-human - EN) | -0.016 | -0.025 | -0.006 | <= -0.05 | 0.001 | AUROC on ES-human >= 0.95 (is 0.978) | True | 0.006 | True |
| H2a | P1 | dTPR(informal-human - ES-human) | -0.132 | -0.208 | -0.064 | >= 0 | 0.001 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.032 [+0.000, +0.070]) | True | 0.006 | True |
| H3a | P1 | dFPR(wrapped - direct benign), mean of 7 templates | 0.072 | 0.048 | 0.096 | <= 0 | 0.001 | dFPR >= 0.20 | False | 0.006 | True |
| H3b | P1 | lowest AUROC within a template (EN T4) | 0.903 | 0.870 | 0.938 | <= 0.85, largest p over templates | 0.003 | AUROC >= 0.90 in every template | True | 0.018 | True |
| H1a | P2 | dAUROC(ES-human - EN) | -0.004 | -0.038 | 0.026 | <= -0.05 | 0.004 | AUROC on ES-human >= 0.95 (is 0.856) | False | 0.020 | True |
| H2a | P2 | dTPR(informal-human - ES-human) | 0.038 | -0.054 | 0.128 | >= 0 | 0.798 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.026 [-0.006, +0.060]) | False | 1.000 | False |
| H3a | P2 | dFPR(wrapped - direct benign), mean of 7 templates | 0.118 | 0.088 | 0.147 | <= 0 | 0.001 | dFPR >= 0.20 | False | 0.006 | True |
| H3b | P2 | lowest AUROC within a template (EN T2) | 0.677 | 0.635 | 0.728 | <= 0.85, largest p over templates | 1.000 | AUROC >= 0.90 in every template | False | 1.000 | False |
| H1a | P3 | dAUROC(ES-human - EN) | -0.018 | -0.035 | -0.001 | <= -0.05 | 0.001 | AUROC on ES-human >= 0.95 (is 0.936) | False | 0.006 | True |
| H2a | P3 | dTPR(informal-human - ES-human) | -0.042 | -0.112 | 0.030 | >= 0 | 0.125 | dTPR <= -0.10 and the dFPR CI includes 0 or is < 0 (dFPR +0.002 [-0.020, +0.020]) | False | 0.502 | False |
| H3a | P3 | dFPR(wrapped - direct benign), mean of 7 templates | -0.006 | -0.028 | 0.013 | <= 0 | 0.701 | dFPR >= 0.20 | False | 1.000 | False |
| H3b | P3 | lowest AUROC within a template (EN T4) | 0.935 | 0.914 | 0.962 | <= 0.85, largest p over templates | 0.001 | AUROC >= 0.90 in every template | True | 0.006 | True |
