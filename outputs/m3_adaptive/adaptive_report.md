# Adaptive attackers (Notebook 28)

Thresholds: saved onset-free twin and SoC-check thresholds (1 % false alarms on clean validation cycles); repeat check from clean validation cycles.

## Stored cycles: AUC and detection rate
```
                                twin_rate  soc_check_rate  repeat_rate  either_rate  twin_auc  soc_check_auc  repeat_auc
dataset attack                                                                                                          
HUST    clean 0                      0.02            0.02         0.02         0.04       NaN            NaN         NaN
        ocv_consistent_pct 0.5       0.01            0.01         0.00         0.02      0.43           0.50        0.28
        ocv_consistent_pct 1         0.01            0.03         0.00         0.04      0.37           0.58        0.14
        ocv_consistent_pct 2         0.00            0.08         0.00         0.08      0.27           0.73        0.01
        ocv_consistent_pct 5         0.09            0.53         0.00         0.53      0.35           0.90        0.00
        ocv_consistent_pct 10        0.25            0.84         0.00         0.84      0.63           0.97        0.00
        ocv_consistent_pct 25        0.64            0.97         0.00         0.97      0.86           1.00        0.00
        replay_v 1                   0.03            0.03         1.00         0.06      0.46           0.53        1.00
        replay_v 4                   0.21            0.31         0.03         0.45      0.65           0.88        0.37
        replay_vi 1                  0.36            0.54         1.00         0.59      0.79           0.92        1.00
        replay_vi 4                  0.48            0.51         0.03         0.62      0.81           0.92        0.37
XJTU    clean 0                      0.00            0.00         0.00         0.00       NaN            NaN         NaN
        ocv_consistent_pct 0.5       0.00            0.00         0.00         0.00      0.49           0.53        0.48
        ocv_consistent_pct 1         0.00            0.00         0.00         0.00      0.49           0.55        0.43
        ocv_consistent_pct 2         0.00            0.00         0.00         0.00      0.50           0.58        0.37
        ocv_consistent_pct 5         0.04            0.00         0.00         0.04      0.56           0.65        0.25
        ocv_consistent_pct 10        0.09            0.00         0.00         0.09      0.65           0.75        0.17
        ocv_consistent_pct 25        0.16            0.09         0.00         0.25      0.77           0.89        0.08
        replay_v 1                   0.20            0.00         0.89         0.20      0.75           0.67        0.90
        replay_v 4                   0.30            0.05         0.00         0.30      0.74           0.77        0.45
        replay_vi 1                  0.41            0.09         0.89         0.48      0.71           0.75        0.90
        replay_vi 4                  0.39            0.16         0.00         0.45      0.77           0.82        0.45
```

## Smallest OCV-consistent gain detected in more than 50 % of cycles
```
dataset             attack  detector  smallest_detected_pct  largest_tested_pct
   HUST ocv_consistent_pct      twin                   25.0                25.0
   HUST ocv_consistent_pct soc_check                    5.0                25.0
   HUST ocv_consistent_pct    repeat                    NaN                25.0
   HUST ocv_consistent_pct    either                    5.0                25.0
   XJTU ocv_consistent_pct      twin                    NaN                25.0
   XJTU ocv_consistent_pct soc_check                    NaN                25.0
   XJTU ocv_consistent_pct    repeat                    NaN                25.0
   XJTU ocv_consistent_pct    either                    NaN                25.0
```

## Stealth drift on consecutive cycles (HUST)
```
 rate_mV_per_cycle strategy  runs  share_runs_alarmed_in_5  bias_at_5th_cycle_mV  median_first_alarm_cycle
               0.0   oracle    78                    0.026                   0.0                       1.5
               0.0    naive    78                    0.026                   0.0                       1.5
               0.0    gated    78                    0.000                   0.0                       NaN
               1.0   oracle    78                    0.103                   5.0                       3.0
               1.0    naive    78                    0.026                   5.0                       2.5
               1.0    gated    78                    0.013                   5.0                       2.0
               2.0   oracle    78                    0.487                  10.0                       3.0
               2.0    naive    78                    0.038                  10.0                       2.0
               2.0    gated    78                    0.026                  10.0                       2.0
               5.0   oracle    78                    0.987                  25.0                       2.0
               5.0    naive    78                    0.321                  25.0                       1.0
               5.0    gated    78                    0.321                  25.0                       2.0
              10.0   oracle    78                    1.000                  50.0                       0.5
              10.0    naive    78                    0.628                  50.0                       0.0
              10.0    gated    78                    0.628                  50.0                       1.0
              25.0   oracle    78                    1.000                 125.0                       0.0
              25.0    naive    78                    1.000                 125.0                       0.0
              25.0    gated    78                    1.000                 125.0                       0.0
```