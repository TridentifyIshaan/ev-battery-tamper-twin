# Positive, regularised R0 (Notebook 41)

Consecutive-cycle bundle, onset-free reference, thresholds at 1 % clean false alarms on validation per variant; Tier C threshold the larger of HUST and XJTU.

Chosen on validation: **base**

## Validation mean AUC
```
                  HUST   XJTU
base             0.990  0.719
bound            0.990  0.719
bound+prior 0.1  0.989  0.719
bound+prior 1    0.989  0.719
bound+prior 10   0.989  0.719
```

## Test and Tier C
```
variant               base  bound bound+prior 0.1 bound+prior 1 bound+prior 10
chosen                True  False           False         False          False
HUST mean AUC        0.989  0.989           0.989         0.989          0.989
HUST AUC from start  0.997  0.997           0.997         0.997          0.997
HUST clean FA        0.013  0.013           0.011         0.011          0.011
XJTU mean AUC        0.608  0.608           0.608         0.607          0.607
XJTU AUC from start  0.637  0.637           0.636         0.636          0.636
XJTU clean FA        0.011  0.011           0.022         0.022          0.022
Tier C FA            0.029  0.029           0.029         0.029          0.029
FA RWTH                0.0    0.0             0.0           0.0            0.0
FA SDU               0.094  0.094           0.094         0.095          0.095
FA SNL_LFP           0.023  0.023           0.025         0.025          0.025
FA UL_Purdue           0.0    0.0             0.0           0.0            0.0
```

## R0 stability (clean cycles)
```
                                  negative_share  r0_median_mohm  r0_rel_p95  r0_rel_p05  first_fit_near_zero
group            variant                                                                                     
HUST             base                      0.000          47.925       1.068       0.785                0.000
                 bound                     0.000          47.925       1.068       0.785                0.000
                 bound+prior 0.1           0.000          48.615       1.015       0.954                0.000
                 bound+prior 1             0.000          48.634       1.002       0.995                0.000
                 bound+prior 10            0.000          48.616       1.000       0.999                0.000
Tier C RWTH      base                      0.357           4.031       5.843      -3.172                0.022
                 bound                     0.000           4.031       5.258       0.000                0.356
                 bound+prior 0.1           0.000           3.502       1.004       0.996                0.356
                 bound+prior 1             0.000           3.496       1.000       1.000                0.356
                 bound+prior 10            0.000           3.496       1.000       1.000                0.356
Tier C SDU       base                      0.081          51.378       8.192      -1.778                0.010
                 bound                     0.000          51.378       5.488       0.251                0.129
                 bound+prior 0.1           0.000          49.890       1.311       0.966                0.129
                 bound+prior 1             0.000          48.536       1.033       0.996                0.129
                 bound+prior 10            0.000          48.506       1.003       1.000                0.129
Tier C SNL_LFP   base                      0.020         503.850       1.943       0.975                0.000
                 bound                     0.000         503.850       1.943       0.975                0.000
                 bound+prior 0.1           0.000         502.407       1.077       0.998                0.000
                 bound+prior 1             0.000         504.643       1.008       1.000                0.000
                 bound+prior 10            0.000         504.670       1.001       1.000                0.000
Tier C UL_Purdue base                      0.015          94.912       1.713      -1.233                0.000
                 bound                     0.000          94.912       1.240       0.820                0.112
                 bound+prior 0.1           0.000          89.503       1.153       0.896                0.112
                 bound+prior 1             0.000          86.903       1.035       0.979                0.112
                 bound+prior 10            0.000          86.894       1.004       0.998                0.112
XJTU             base                      0.027          26.633       2.573       0.005                0.000
                 bound                     0.000          26.633       1.693       0.151                0.044
                 bound+prior 0.1           0.000          30.282       1.127       0.850                0.044
                 bound+prior 1             0.000          31.590       1.015       0.983                0.044
                 bound+prior 10            0.000          31.590       1.001       0.998                0.044
```