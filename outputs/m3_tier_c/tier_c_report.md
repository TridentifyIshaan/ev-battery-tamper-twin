# Tier C negative control: twin drift and false alarms by SoH range (Notebook 31)

Thresholds (larger of HUST and XJTU validation): twin 287.2, range check 479.8. 1329 scored cycles of 60 cells; 1329 with an SoH value.

## False-alarm rate by SoH range
```
            cycles  cells   twin  combined  frozen twin  median fit error (mV)
soh_range                                                                     
>95 %        706.0   60.0  0.001     0.001        0.000                 69.546
90 to 95 %   297.0   52.0  0.000     0.000        0.074                 34.839
85 to 90 %   129.0   32.0  0.031     0.031        0.295                 31.052
<85 %        197.0   34.0  0.015     0.015        0.604                 30.680
```

## By dataset and range
```
                      cycles  cells   twin  combined  frozen twin  median fit error (mV)
dataset   soh_range                                                                     
RWTH      90 to 95 %    60.0    9.0  0.000     0.000        0.000                131.903
          >95 %        285.0   15.0  0.000     0.000        0.000                132.024
SDU       85 to 90 %    44.0   15.0  0.045     0.045        0.864                 23.419
          90 to 95 %    55.0   15.0  0.000     0.000        0.400                 20.336
          <85 %        119.0   15.0  0.025     0.025        1.000                 29.847
          >95 %        112.0   15.0  0.009     0.009        0.000                 15.911
SNL_LFP   85 to 90 %    22.0    6.0  0.091     0.091        0.000                 19.816
          90 to 95 %   113.0   15.0  0.000     0.000        0.000                 26.756
          <85 %         25.0    4.0  0.000     0.000        0.000                 17.685
          >95 %        153.0   15.0  0.000     0.000        0.000                 29.933
UL_Purdue 85 to 90 %    63.0   11.0  0.000     0.000        0.000                 41.233
          90 to 95 %    69.0   13.0  0.000     0.000        0.000                 50.715
          <85 %         53.0   15.0  0.000     0.000        0.000                 48.707
          >95 %        156.0   15.0  0.000     0.000        0.000                 67.638
```

## Drift summary (Spearman correlation with SoH, R0 relative to first fit)
```
           spearman_r0_vs_soh  spearman_ocvspan_vs_soh  soh_min  soh_median  r0_rel_median  r0_rel_p95
RWTH                   -0.006                   -0.003   92.266      97.040          0.902      26.893
SDU                    -0.306                    0.769   65.135      90.496          1.200      38.653
SNL_LFP                 0.266                    0.062   73.239      94.945          1.271       4.339
UL_Purdue              -0.187                    0.359   58.577      94.066          1.328      29.832
```

All cycles: {"cycles": 1329.0, "cells": 60.0, "twin": 0.006, "combined": 0.006, "frozen twin": 0.1347, "median fit error (mV)": 42.0298}