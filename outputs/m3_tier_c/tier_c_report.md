# Tier C negative control: twin drift and false alarms by SoH range (Notebook 31)

Thresholds (larger of HUST and XJTU validation): twin 287.2, range check 479.8. 1329 scored cycles of 60 cells; 1322 with an SoH value.

## False-alarm rate by SoH range
```
            cycles  cells   twin  combined  frozen twin  median fit error (mV)
soh_range                                                                     
>95 %        699.0   60.0  0.001     0.001        0.000                 70.858
90 to 95 %   297.0   52.0  0.000     0.000        0.074                 35.373
85 to 90 %   129.0   32.0  0.031     0.031        0.287                 31.108
<85 %        197.0   34.0  0.015     0.015        0.604                 30.744
```

## By dataset and range
```
                      cycles  cells   twin  combined  frozen twin  median fit error (mV)
dataset   soh_range                                                                     
RWTH      90 to 95 %    60.0    9.0  0.000     0.000        0.000                131.904
          >95 %        285.0   15.0  0.000     0.000        0.000                132.028
SDU       85 to 90 %    44.0   15.0  0.045     0.045        0.841                 23.422
          90 to 95 %    55.0   15.0  0.000     0.000        0.400                 20.409
          <85 %        119.0   15.0  0.025     0.025        1.000                 29.853
          >95 %        112.0   15.0  0.009     0.009        0.000                 15.911
SNL_LFP   85 to 90 %    22.0    6.0  0.091     0.091        0.000                 19.824
          90 to 95 %   113.0   15.0  0.000     0.000        0.000                 28.631
          <85 %         25.0    4.0  0.000     0.000        0.000                 17.677
          >95 %        146.0   15.0  0.000     0.000        0.000                 32.374
UL_Purdue 85 to 90 %    63.0   11.0  0.000     0.000        0.000                 41.314
          90 to 95 %    69.0   13.0  0.000     0.000        0.000                 50.731
          <85 %         53.0   15.0  0.000     0.000        0.000                 49.462
          >95 %        156.0   15.0  0.000     0.000        0.000                 68.542
```

## Drift summary (Spearman correlation with SoH, R0 relative to first fit)
```
           spearman_r0_vs_soh  spearman_ocvspan_vs_soh  soh_min  soh_median  r0_rel_median  r0_rel_p95  r0_negative_share
RWTH                    0.252                   -0.004   92.266      97.040          0.999       1.004                0.0
SDU                    -0.395                    0.769   65.135      90.496          1.015       2.893                0.0
SNL_LFP                 0.247                   -0.002   73.239      94.826          1.042       2.597                0.0
UL_Purdue              -0.313                    0.337   58.577      94.066          1.096       2.546                0.0
```

All cycles: {"cycles": 1329.0, "cells": 60.0, "twin": 0.006, "combined": 0.006, "frozen twin": 0.1339, "median fit error (mV)": 42.5465}