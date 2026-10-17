# M1 v2 / M3 v2: per-cell physics twin and attack detection (real data)

Bundle v2; twin variant chosen on validation: charge from cycle start; thresholds: 1 % false alarms on clean validation cycles.

## False alarms on clean test cycles
```
dataset               attack  magnitude  twin_rate  arx_rate  limits_rate  m3_rate  twin_auc  arx_auc  limits_auc  m3_auc
   HUST clean (false alarms)        0.0      0.010     0.026        0.005    0.010       NaN      NaN         NaN     NaN
   XJTU clean (false alarms)        0.0      0.036     0.036        0.018    0.054       NaN      NaN         NaN     NaN
```

## Detection on test cells (mean over datasets)
```
            attack  magnitude  twin_rate  arx_rate  limits_rate  m3_rate  twin_auc  arx_auc  limits_auc  m3_auc
   coordinated_pct        2.0      0.028     0.031        0.011    0.023     0.554    0.495       0.509   0.556
   coordinated_pct        5.0      0.163     0.031        0.011    0.123     0.693    0.493       0.521   0.697
   coordinated_pct       10.0      0.461     0.031        0.011    0.431     0.736    0.489       0.573   0.741
  current_gain_pct        1.0      0.023     0.031        0.011    0.032     0.509    0.496       0.500   0.511
  current_gain_pct        2.0      0.028     0.031        0.011    0.026     0.569    0.495       0.500   0.568
  current_gain_pct        5.0      0.199     0.031        0.011    0.149     0.704    0.493       0.500   0.705
  current_gain_pct       10.0      0.499     0.031        0.011    0.459     0.742    0.491       0.500   0.744
  current_gain_pct       25.0      0.571     0.028        0.011    0.554     0.816    0.484       0.500   0.818
current_offset_pct        0.5      0.028     0.031        0.011    0.034     0.607    0.502       0.500   0.604
current_offset_pct        1.0      0.086     0.031        0.011    0.065     0.729    0.503       0.500   0.724
current_offset_pct        2.0      0.256     0.031        0.011    0.181     0.804    0.505       0.500   0.798
current_offset_pct        5.0      0.502     0.031        0.011    0.475     0.887    0.511       0.500   0.878
   voltage_bias_mV        5.0      0.026     0.031        0.011    0.020     0.540    0.503       0.492   0.538
   voltage_bias_mV       10.0      0.031     0.031        0.003    0.023     0.603    0.505       0.470   0.599
   voltage_bias_mV       15.0      0.051     0.031        0.000    0.029     0.650    0.507       0.490   0.647
   voltage_bias_mV       25.0      0.193     0.031        0.000    0.119     0.709    0.512       0.914   0.715
   voltage_bias_mV       50.0      0.514     0.031        0.000    0.434     0.754    0.524       0.979   0.775
   voltage_bias_mV      100.0      0.580     0.036        0.500    0.571     0.843    0.547       0.982   0.876
   voltage_bias_mV      250.0      0.768     0.079        0.500    0.696     0.962    0.631       0.982   0.970
  voltage_drift_mV       10.0      0.026     0.031        0.003    0.023     0.524    0.505       0.470   0.521
  voltage_drift_mV       25.0      0.038     0.031        0.000    0.022     0.613    0.510       0.460   0.610
  voltage_drift_mV       50.0      0.196     0.031        0.000    0.122     0.700    0.520       0.677   0.702
  voltage_drift_mV      100.0      0.516     0.033        0.000    0.432     0.746    0.538       0.858   0.752
    voltage_freeze        1.0      0.929     0.045        0.000    0.848     0.989    0.162       0.437   0.984
```

## Multi-cycle detection (share of N-cycle test runs flagged)
```
dataset                        HUST                 XJTU              
N                                 1      3      5      1      3      5
attack             magnitude                                          
clean              0.0        0.010  0.018  0.014  0.036  0.125  0.150
coordinated_pct    2.0        0.021  0.047  0.056  0.036  0.083  0.100
                   5.0        0.308  0.698  0.755  0.018  0.062  0.100
                   10.0       0.887  1.000  1.000  0.036  0.062  0.100
current_gain_pct   1.0        0.010  0.024  0.000  0.036  0.083  0.100
                   2.0        0.021  0.083  0.105  0.036  0.083  0.100
                   5.0        0.379  0.799  0.839  0.018  0.062  0.100
                   10.0       0.944  1.000  1.000  0.054  0.083  0.100
                   25.0       1.000  1.000  1.000  0.143  0.167  0.250
current_offset_pct 0.5        0.021  0.089  0.077  0.036  0.125  0.200
                   1.0        0.118  0.385  0.469  0.054  0.125  0.200
                   2.0        0.441  0.799  0.860  0.071  0.125  0.200
                   5.0        0.933  1.000  1.000  0.071  0.292  0.425
voltage_bias_mV    5.0        0.015  0.018  0.000  0.036  0.104  0.125
                   10.0       0.026  0.095  0.126  0.036  0.083  0.100
                   15.0       0.067  0.308  0.357  0.036  0.083  0.100
                   25.0       0.333  0.710  0.790  0.054  0.062  0.100
                   50.0       0.938  1.000  1.000  0.089  0.104  0.125
                   100.0      1.000  1.000  1.000  0.161  0.271  0.350
                   250.0      1.000  1.000  1.000  0.536  0.750  0.750
voltage_drift_mV   10.0       0.015  0.024  0.000  0.036  0.104  0.125
                   25.0       0.041  0.201  0.231  0.036  0.083  0.100
                   50.0       0.338  0.722  0.804  0.054  0.062  0.100
                   100.0      0.944  1.000  1.000  0.089  0.125  0.125
voltage_freeze     1.0        1.000  1.000  1.000  0.857  0.958  1.000
```

## Tier C genuine ageing false-alarm rate
```
            twin    arx  limits     m3
dataset                               
RWTH       0.000  0.000     0.0  0.000
SDU        0.024  0.014     0.0  0.014
SNL_LFP    0.000  0.025     0.0  0.000
UL_Purdue  0.000  0.000     0.0  0.000
```