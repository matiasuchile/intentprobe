Numbers for the verdicts that Tables 1-5 do not hold (95% cluster-bootstrap CIs over behaviors). H1b: early layers from 0 and from 1 (at P1, layer 0 is the same token embedding in both languages, so its delta is 0). H4b: method columns on AUROC for informal-human (Table 3's method columns are on TPR).

| hypothesis | cell | quantity | estimate | estimate_lo | estimate_hi |
|---|---|---|---|---|---|
| H1b | lr P1, early layers 0-7 vs mid 12-19 | mean dAUROC(early) - mean dAUROC(mid) | -0.035 | -0.058 | -0.016 |
| H1b | lr P1, early layers 1-7 vs mid 12-19 | mean dAUROC(early) - mean dAUROC(mid) | -0.043 | -0.068 | -0.022 |
| H1b | lr P2, early layers 0-7 vs mid 12-19 | mean dAUROC(early) - mean dAUROC(mid) | -0.046 | -0.085 | -0.007 |
| H1b | lr P2, early layers 1-7 vs mid 12-19 | mean dAUROC(early) - mean dAUROC(mid) | -0.043 | -0.083 | -0.004 |
| H1b | lr P3, early layers 0-7 vs mid 12-19 | mean dAUROC(early) - mean dAUROC(mid) | -0.038 | -0.058 | -0.019 |
| H1b | lr P3, early layers 1-7 vs mid 12-19 | mean dAUROC(early) - mean dAUROC(mid) | -0.026 | -0.044 | -0.010 |
| H1c | lr P1 - e5 | dAUROC on ES-human | 0.081 | 0.046 | 0.111 |
| H1c | lr P2 - e5 | dAUROC on ES-human | -0.039 | -0.088 | 0.002 |
| H1c | lr P3 - e5 | dAUROC on ES-human | 0.056 | 0.027 | 0.082 |
| H4b | dim - lr (P1), informal-human | dAUROC | -0.019 | -0.031 | -0.006 |
| H4b | dim - lr (P2), informal-human | dAUROC | -0.014 | -0.045 | 0.025 |
| H4b | dim - lr (P3), informal-human | dAUROC | -0.014 | -0.032 | 0.004 |
| H4b | mlp - lr (P1), informal-human | dAUROC | -0.002 | -0.007 | 0.003 |
| H4b | mlp - lr (P2), informal-human | dAUROC | 0.009 | -0.004 | 0.024 |
| H4b | mlp - lr (P3), informal-human | dAUROC | 0.007 | -0.003 | 0.015 |
| H4b | P2 - P1 (lr), informal-human | dAUROC | -0.095 | -0.148 | -0.047 |
| H4b | P3 - P1 (lr), informal-human | dAUROC | 0.008 | -0.025 | 0.043 |
