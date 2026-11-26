# Onset-free diagnosis, repair and the adaptive attacker under the fused detector (Notebook 49)

## OCV-consistent attacker (test cells)
```
dataset  gain_pct   n  auc_fused  auc_twin  auc_soc_check  auc_repeat  rate_fused  rate_twin  rate_soc_check  rate_repeat
   HUST       1.0 624      0.646     0.605          0.738       0.005       0.061      0.000           0.061          0.0
   HUST       2.0 624      0.829     0.851          0.804       0.000       0.151      0.016           0.136          0.0
   HUST       5.0 624      0.964     0.982          0.885       0.000       0.739      0.688           0.312          0.0
   HUST      10.0 624      0.979     0.990          0.936       0.000       0.894      0.875           0.434          0.0
   HUST      25.0 624      0.990     0.994          0.976       0.000       0.933      0.907           0.506          0.0
   XJTU       1.0 182      0.535     0.503          0.568       0.232       0.055      0.011           0.044          0.0
   XJTU       2.0 182      0.587     0.529          0.603       0.166       0.060      0.011           0.049          0.0
   XJTU       5.0 182      0.667     0.613          0.661       0.043       0.132      0.071           0.060          0.0
   XJTU      10.0 182      0.742     0.675          0.720       0.008       0.225      0.121           0.104          0.0
   XJTU      25.0 182      0.822     0.739          0.804       0.000       0.451      0.231           0.225          0.0
```

## M5 without a known onset
```
{
 "train_cycles": 294849,
 "test_attacked": 46998,
 "test_alarmed": 34162,
 "acc_on_alarms": 0.9579,
 "balanced_acc_on_alarms": 0.9674,
 "macro_f1_on_alarms": 0.9504,
 "acc_all_attacked": 0.9508,
 "balanced_acc_all_attacked": 0.9606
}
```
```
                               n  accuracy most_common_wrong
dataset true_family                                         
HUST    coordinated_pct     4869     0.997  current_gain_pct
        current_gain_pct    6504     0.998   coordinated_pct
        current_offset_pct  4627     1.000                  
        replay              3731     1.000                  
        voltage_bias_mV     6385     0.802  voltage_drift_mV
        voltage_drift_mV    2375     0.990   voltage_bias_mV
        voltage_freeze      2496     1.000                  
XJTU    coordinated_pct      203     0.916  current_gain_pct
        current_gain_pct     239     0.849   coordinated_pct
        current_offset_pct   253     1.000                  
        replay              1513     1.000                  
        voltage_bias_mV      210     0.719  voltage_drift_mV
        voltage_drift_mV      73     0.849   voltage_bias_mV
        voltage_freeze       684     1.000                  
```

By onset mode:
```
mode
earlier    0.913
fixed30    0.997
random     0.984
replay     1.000
start      0.915
```

Confusion (rows: true, normalised):
```
                    coordinated_pct  current_gain_pct  current_offset_pct  replay  voltage_bias_mV  voltage_drift_mV  voltage_freeze
coordinated_pct                0.99              0.00                 0.0     0.0             0.00              0.00             0.0
current_gain_pct               0.01              0.99                 0.0     0.0             0.00              0.00             0.0
current_offset_pct             0.00              0.00                 1.0     0.0             0.00              0.00             0.0
replay                         0.00              0.00                 0.0     1.0             0.00              0.00             0.0
voltage_bias_mV                0.00              0.00                 0.0     0.0             0.80              0.20             0.0
voltage_drift_mV               0.00              0.00                 0.0     0.0             0.01              0.99             0.0
voltage_freeze                 0.00              0.00                 0.0     0.0             0.00              0.00             1.0
```

## M6 without a known onset (alarmed voltage attacks; median RMSE over the truly attacked span, mV; by attack, then by magnitude)
```
                     n  onset_err_median  received    hold  predict  debias  detrend  chosen_by_M5  chosen_better_than_received
attack                                                                                                                         
replay_v          1990              0.88     44.58  113.98    40.64   44.86    43.44         40.64                         0.39
voltage_bias_mV   6595              0.00     25.00  532.92    32.40    0.84     3.24          2.24                         0.98
voltage_drift_mV  2448              0.09     28.88  389.44    31.52   11.45     4.16          4.12                         0.97
voltage_freeze    3180              0.00    536.62  537.07    58.99  229.15   159.71         58.99                         1.00
```
```
                               n  onset_err_median  received    hold  predict  debias  detrend  chosen_by_M5  chosen_better_than_received
attack           magnitude                                                                                                               
replay_v         1.0         614              0.97      2.65   63.88    24.65   12.13    13.06         24.65                         0.15
                 4.0         476              0.96      7.42   69.04    29.03   20.30    20.72         29.03                         0.27
                 10.0        444              0.64     54.25  150.93    51.16   55.40    55.01         51.16                         0.55
                 24.0        456              0.68     67.07  141.43    58.80   64.59    62.62         58.80                         0.67
voltage_bias_mV  15.0       1682              0.00     15.00  539.85    30.88    0.84     2.74          0.84                         0.96
                 25.0       2338              0.00     25.00  539.76    32.75    0.71     3.22          0.71                         0.98
                 50.0       2575              0.00     50.00  515.48    33.84    1.05     3.84          3.55                         0.99
voltage_drift_mV 50.0       2448              0.09     28.88  389.44    31.52   11.45     4.16          4.12                         0.97
voltage_freeze   1.0        3180              0.00    536.62  537.07    58.99  229.15   159.71         58.99                         1.00
```