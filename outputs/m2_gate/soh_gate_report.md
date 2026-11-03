# Trust-aware SOH (Notebook 25)

Gradient boosting SOH model (Notebook 13 windows) retrained on training cells; attacks over the whole cycle;
onset-free twin score (align `none`) with the Notebook 19 thresholds. Harmful: |SOH shift| > 1 pp.

## Rebuilt minus stored-curve estimate on clean cycles (pp)
```
         count   25%   50%   75%
dataset                         
HUST     299.0  0.60  0.95  1.59
XJTU      85.0 -3.61 -0.97 -0.02
```

## Per attack
```
dataset             attack  magnitude  cycles  median |shift| pp  p95 |shift| pp  harmful %  flagged %  harmful and released %  p95 |shift| released pp
   HUST              clean        0.0   299.0               0.00            0.00       0.00       2.68                    0.00                     0.00
   HUST    coordinated_pct        5.0   299.0               0.79            4.36      43.48      39.80                   37.12                     4.51
   HUST    coordinated_pct       10.0   299.0               2.20            6.91      69.57      81.61                   18.39                     7.62
   HUST   current_gain_pct        2.0   299.0               0.45            2.04      28.43       2.34                   28.43                     2.04
   HUST   current_gain_pct        5.0   299.0               0.99            4.82      49.16      43.81                   39.46                     5.06
   HUST   current_gain_pct       10.0   299.0               2.66            8.25      72.24      86.29                   13.71                     8.35
   HUST current_offset_pct        2.0   299.0               1.29            3.83      62.54      86.62                   11.71                     4.72
   HUST    voltage_bias_mV       10.0   299.0               0.63            2.09      33.78      44.48                   15.72                     2.00
   HUST    voltage_bias_mV       25.0   299.0               2.15            6.32      66.56      87.63                    3.34                     6.72
   HUST    voltage_bias_mV       50.0   299.0               8.82           12.73      96.66     100.00                    0.00                      NaN
   HUST   voltage_drift_mV       50.0   299.0               0.90            3.67      42.81      91.30                    1.67                     1.34
   HUST     voltage_freeze        1.0   299.0               4.48           17.82      86.62     100.00                    0.00                      NaN
   XJTU              clean        0.0    85.0               0.00            0.00       0.00       2.35                    0.00                     0.00
   XJTU    coordinated_pct        5.0    85.0               1.19            3.97      56.47       2.35                   56.47                     3.98
   XJTU    coordinated_pct       10.0    85.0               2.13            6.41      72.94       9.41                   64.71                     6.45
   XJTU   current_gain_pct        2.0    85.0               0.68            2.55      29.41       2.35                   29.41                     2.64
   XJTU   current_gain_pct        5.0    85.0               1.23            4.61      61.18       2.35                   60.00                     4.71
   XJTU   current_gain_pct       10.0    85.0               2.46            6.26      78.82      10.59                   69.41                     6.30
   XJTU current_offset_pct        2.0    85.0               1.93           11.05      61.18      15.29                   55.29                    11.64
   XJTU    voltage_bias_mV       10.0    85.0               0.69            1.66      31.76       2.35                   30.59                     1.66
   XJTU    voltage_bias_mV       25.0    85.0               1.17            3.18      54.12       3.53                   51.76                     3.19
   XJTU    voltage_bias_mV       50.0    85.0               1.43            4.06      60.00       9.41                   54.12                     4.14
   XJTU   voltage_drift_mV       50.0    85.0               1.00            3.27      50.59       3.53                   49.41                     3.34
   XJTU     voltage_freeze        1.0    85.0               1.69           12.36      62.35     100.00                    0.00                      NaN
```