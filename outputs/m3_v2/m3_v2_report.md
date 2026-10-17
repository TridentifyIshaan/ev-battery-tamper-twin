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

## Tier C genuine ageing false-alarm rate
```
            twin    arx  limits     m3
dataset                               
RWTH       0.000  0.000     0.0  0.000
SDU        0.024  0.014     0.0  0.014
SNL_LFP    0.000  0.025     0.0  0.000
UL_Purdue  0.000  0.000     0.0  0.000
```