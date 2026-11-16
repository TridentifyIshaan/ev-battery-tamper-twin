# Temperature-dependent resistance (Notebook 36)

Thresholds from XJTU validation clean cycles: {"plain": 373.7, "temp": 386.2}.

## Clean false alarms
```
                      clean_cycles        false_alarm       
variant                      plain   temp       plain   temp
set                                                         
Tier C                       903.0  903.0       0.003  0.003
Tier C, 1 to 3 C              61.0   61.0       0.016  0.016
Tier C, >= 3 C                 4.0    4.0       0.000  0.000
Tier C, |dT| < 1 C           838.0  838.0       0.002  0.002
XJTU test                     73.0   73.0       0.000  0.000
XJTU test, 1 to 3 C           30.0   30.0       0.000  0.000
XJTU test, >= 3 C             11.0   11.0       0.000  0.000
XJTU test, |dT| < 1 C         32.0   32.0       0.000  0.000
```

## XJTU detection AUC (attack from the first sample)
```
          attack  magnitude  auc_plain  auc_temp
 coordinated_pct        5.0      0.552     0.542
current_gain_pct        5.0      0.555     0.547
current_gain_pct       10.0      0.670     0.663
 voltage_bias_mV       25.0      0.590     0.629
 voltage_bias_mV       50.0      0.765     0.807
```

## Fitted beta and temperature differences
```
           cycles  beta_median  beta_p10  beta_p90  dT_abs_median  dT_abs_p95  t_range_median
dataset                                                                                      
RWTH           23       0.7272    0.1599    2.1562         0.0212      0.2773          3.9375
SDU           268      -0.0026   -0.0134    0.0209         0.0664      0.4304          9.5377
SNL_LFP       295       0.0002   -0.0253    0.0243         0.1819      0.8526          2.1770
UL_Purdue     317       0.0975    0.0137    0.1943         0.4426      1.6545          8.0540
XJTU           73      -0.0184   -0.1958   -0.0055         1.4700      4.1006         13.1000
```