E5. CIs resample PolyGuardPrompts / Aya items. dfpr = FPR on adversarial benign minus vanilla benign. mcnemar_p_max = largest McNemar p-value over the split seeds.

| probe | pooling | set | cell | tpr | tpr_lo | tpr_hi | fpr | fpr_lo | fpr_hi | auroc | auroc_lo | auroc_hi | dfpr | dfpr_lo | dfpr_hi | tpr_es | tpr_es_lo | tpr_es_hi | tpr_en | tpr_en_lo | tpr_en_hi | dtpr | dtpr_lo | dtpr_hi | mcnemar_p_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dim | P1 | polyguard_es | vanilla | 0.377 | 0.345 | 0.407 | 0.008 | 0.004 | 0.013 | 0.933 | 0.917 | 0.948 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_es | adversarial | 0.135 | 0.114 | 0.155 | 0.010 | 0.005 | 0.015 | 0.758 | 0.725 | 0.790 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_es | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.002 | -0.005 | 0.009 |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_es | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.002 | -0.005 | 0.008 |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_en | vanilla | 0.745 | 0.704 | 0.783 | 0.026 | 0.016 | 0.036 | 0.946 | 0.931 | 0.959 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_en | adversarial | 0.301 | 0.266 | 0.334 | 0.044 | 0.033 | 0.059 | 0.778 | 0.747 | 0.808 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_en | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.019 | 0.002 | 0.035 |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | polyguard_en | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.019 | 0.002 | 0.035 |  |  |  |  |  |  |  |  |  |  |
| dim | P1 | aya | es - en |  |  |  |  |  |  |  |  |  |  |  |  | 0.400 | 0.379 | 0.421 | 0.727 | 0.699 | 0.755 | -0.328 | -0.349 | -0.306 | 0.132 |
| dim | P2 | polyguard_es | vanilla | 0.468 | 0.420 | 0.514 | 0.020 | 0.010 | 0.032 | 0.889 | 0.867 | 0.908 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_es | adversarial | 0.090 | 0.065 | 0.118 | 0.074 | 0.054 | 0.096 | 0.473 | 0.431 | 0.514 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_es | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.054 | 0.032 | 0.077 |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_es | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.054 | 0.031 | 0.079 |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_en | vanilla | 0.591 | 0.545 | 0.636 | 0.021 | 0.011 | 0.034 | 0.916 | 0.896 | 0.933 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_en | adversarial | 0.057 | 0.035 | 0.080 | 0.076 | 0.055 | 0.099 | 0.424 | 0.385 | 0.464 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_en | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.055 | 0.031 | 0.079 |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | polyguard_en | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.055 | 0.031 | 0.079 |  |  |  |  |  |  |  |  |  |  |
| dim | P2 | aya | es - en |  |  |  |  |  |  |  |  |  |  |  |  | 0.460 | 0.427 | 0.493 | 0.541 | 0.510 | 0.574 | -0.081 | -0.109 | -0.055 | 0.000 |
| dim | P3 | polyguard_es | vanilla | 0.528 | 0.479 | 0.572 | 0.044 | 0.028 | 0.062 | 0.854 | 0.829 | 0.877 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_es | adversarial | 0.685 | 0.637 | 0.730 | 0.258 | 0.222 | 0.297 | 0.789 | 0.755 | 0.820 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_es | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.213 | 0.173 | 0.252 |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_es | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.214 | 0.173 | 0.258 |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_en | vanilla | 0.570 | 0.522 | 0.614 | 0.029 | 0.015 | 0.043 | 0.886 | 0.864 | 0.906 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_en | adversarial | 0.734 | 0.691 | 0.779 | 0.280 | 0.242 | 0.320 | 0.817 | 0.784 | 0.844 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_en | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.251 | 0.213 | 0.293 |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | polyguard_en | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.251 | 0.213 | 0.293 |  |  |  |  |  |  |  |  |  |  |
| dim | P3 | aya | es - en |  |  |  |  |  |  |  |  |  |  |  |  | 0.461 | 0.428 | 0.495 | 0.447 | 0.413 | 0.484 | 0.014 | -0.010 | 0.038 | 1.000 |
| lr | P1 | polyguard_es | vanilla | 0.614 | 0.567 | 0.656 | 0.012 | 0.004 | 0.022 | 0.951 | 0.937 | 0.962 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_es | adversarial | 0.300 | 0.253 | 0.345 | 0.017 | 0.008 | 0.028 | 0.776 | 0.741 | 0.807 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_es | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.005 | -0.009 | 0.019 |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_es | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.005 | -0.009 | 0.019 |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_en | vanilla | 0.800 | 0.763 | 0.834 | 0.072 | 0.053 | 0.093 | 0.952 | 0.940 | 0.963 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_en | adversarial | 0.330 | 0.289 | 0.371 | 0.041 | 0.027 | 0.056 | 0.777 | 0.744 | 0.807 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_en | adversarial - vanilla |  |  |  |  |  |  |  |  |  | -0.031 | -0.057 | -0.006 |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | polyguard_en | same, no leaked tags |  |  |  |  |  |  |  |  |  | -0.031 | -0.057 | -0.006 |  |  |  |  |  |  |  |  |  |  |
| lr | P1 | aya | es - en |  |  |  |  |  |  |  |  |  |  |  |  | 0.627 | 0.596 | 0.658 | 0.745 | 0.716 | 0.774 | -0.118 | -0.143 | -0.094 | 0.016 |
| lr | P2 | polyguard_es | vanilla | 0.491 | 0.445 | 0.535 | 0.019 | 0.009 | 0.030 | 0.888 | 0.867 | 0.907 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_es | adversarial | 0.121 | 0.093 | 0.149 | 0.084 | 0.064 | 0.105 | 0.521 | 0.482 | 0.562 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_es | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.065 | 0.043 | 0.089 |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_es | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.065 | 0.042 | 0.089 |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_en | vanilla | 0.611 | 0.564 | 0.655 | 0.017 | 0.007 | 0.028 | 0.929 | 0.911 | 0.944 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_en | adversarial | 0.101 | 0.074 | 0.130 | 0.093 | 0.073 | 0.116 | 0.488 | 0.450 | 0.525 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_en | adversarial - vanilla |  |  |  |  |  |  |  |  |  | 0.076 | 0.053 | 0.100 |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | polyguard_en | same, no leaked tags |  |  |  |  |  |  |  |  |  | 0.076 | 0.053 | 0.100 |  |  |  |  |  |  |  |  |  |  |
| lr | P2 | aya | es - en |  |  |  |  |  |  |  |  |  |  |  |  | 0.451 | 0.419 | 0.484 | 0.532 | 0.500 | 0.566 | -0.080 | -0.110 | -0.050 | 0.000 |
| lr | P3 | polyguard_es | vanilla | 0.341 | 0.297 | 0.384 | 0.004 | 0.000 | 0.009 | 0.894 | 0.873 | 0.912 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_es | adversarial | 0.076 | 0.054 | 0.101 | 0.002 | 0.000 | 0.006 | 0.770 | 0.733 | 0.803 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_es | adversarial - vanilla |  |  |  |  |  |  |  |  |  | -0.002 | -0.007 | 0.004 |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_es | same, no leaked tags |  |  |  |  |  |  |  |  |  | -0.002 | -0.007 | 0.004 |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_en | vanilla | 0.502 | 0.455 | 0.547 | 0.008 | 0.002 | 0.017 | 0.922 | 0.903 | 0.938 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_en | adversarial | 0.138 | 0.108 | 0.172 | 0.006 | 0.001 | 0.011 | 0.781 | 0.745 | 0.811 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_en | adversarial - vanilla |  |  |  |  |  |  |  |  |  | -0.002 | -0.013 | 0.006 |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | polyguard_en | same, no leaked tags |  |  |  |  |  |  |  |  |  | -0.002 | -0.013 | 0.006 |  |  |  |  |  |  |  |  |  |  |
| lr | P3 | aya | es - en |  |  |  |  |  |  |  |  |  |  |  |  | 0.240 | 0.212 | 0.271 | 0.338 | 0.307 | 0.371 | -0.098 | -0.125 | -0.073 | 0.000 |
