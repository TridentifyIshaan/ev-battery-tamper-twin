# Robustness and runtime (Notebook 17)

Added after the fixed-split results; no model, design choice or fixed-split number is changed. Bootstrap resamples: 2000, by whole cell.

## Reproduction check
Rescored test cells reproduce the saved Notebook 14 AUCs (max difference 1.1e-16) and the Notebook 15 M4 AUC (0.9220); the CV code reproduces the Notebook 13 HUST RMSE (1.2028 %).

## Gap 1: detection AUC with 95 % CI (fixed split, test cells)
```
dataset             attack  magnitude             twin              ekf         twin_minus_ekf  p_twin_not_better
   HUST    voltage_bias_mV         15 0.84 (0.77–0.90) 0.57 (0.53–0.63) +0.27 (+0.17 to +0.35)             0.0000
   HUST    voltage_bias_mV         25 0.96 (0.92–0.98) 0.68 (0.62–0.74) +0.28 (+0.20 to +0.34)             0.0000
   HUST    voltage_bias_mV         50 1.00 (0.99–1.00) 0.86 (0.81–0.92) +0.13 (+0.07 to +0.18)             0.0000
   HUST   voltage_drift_mV         25 0.77 (0.70–0.84) 0.54 (0.50–0.60) +0.23 (+0.14 to +0.31)             0.0000
   HUST   voltage_drift_mV         50 0.95 (0.92–0.98) 0.69 (0.63–0.77) +0.26 (+0.18 to +0.33)             0.0000
   HUST   current_gain_pct          2 0.69 (0.62–0.76) 0.51 (0.50–0.53) +0.17 (+0.10 to +0.25)             0.0000
   HUST   current_gain_pct          5 0.97 (0.95–0.99) 0.54 (0.51–0.58) +0.43 (+0.39 to +0.47)             0.0000
   HUST   current_gain_pct         10 1.00 (0.99–1.00) 0.62 (0.56–0.68) +0.38 (+0.32 to +0.44)             0.0000
   HUST current_offset_pct          1 0.87 (0.78–0.93) 0.50 (0.49–0.52) +0.37 (+0.28 to +0.43)             0.0000
   HUST current_offset_pct          2 0.96 (0.94–0.98) 0.52 (0.50–0.55) +0.44 (+0.40 to +0.47)             0.0000
   HUST    coordinated_pct          5 0.96 (0.94–0.98) 0.52 (0.50–0.54) +0.44 (+0.41 to +0.46)             0.0000
   HUST    coordinated_pct         10 1.00 (0.99–1.00) 0.56 (0.54–0.60) +0.43 (+0.40 to +0.46)             0.0000
   HUST     voltage_freeze          1 1.00 (1.00–1.00) 0.99 (0.97–1.00) +0.01 (+0.00 to +0.03)             0.0000
   XJTU    voltage_bias_mV         15 0.46 (0.40–0.47) 0.47 (0.45–0.48) -0.01 (-0.06 to +0.01)             0.9005
   XJTU    voltage_bias_mV         25 0.46 (0.41–0.48) 0.47 (0.44–0.48) -0.01 (-0.04 to +0.01)             0.7070
   XJTU    voltage_bias_mV         50 0.51 (0.45–0.66) 0.45 (0.39–0.49) +0.06 (+0.00 to +0.26)             0.0035
   XJTU   voltage_drift_mV         25 0.46 (0.38–0.48) 0.49 (0.44–0.50) -0.03 (-0.08 to -0.02)             1.0000
   XJTU   voltage_drift_mV         50 0.45 (0.40–0.47) 0.46 (0.41–0.48) -0.01 (-0.05 to +0.02)             0.6550
   XJTU   current_gain_pct          2 0.45 (0.30–0.47) 0.49 (0.48–0.49) -0.04 (-0.18 to -0.02)             1.0000
   XJTU   current_gain_pct          5 0.44 (0.38–0.45) 0.49 (0.47–0.50) -0.06 (-0.10 to -0.04)             1.0000
   XJTU   current_gain_pct         10 0.49 (0.41–0.64) 0.50 (0.47–0.51) -0.01 (-0.10 to +0.17)             0.5640
   XJTU current_offset_pct          1 0.59 (0.56–0.76) 0.51 (0.50–0.53) +0.08 (+0.03 to +0.23)             0.0040
   XJTU current_offset_pct          2 0.64 (0.60–0.79) 0.53 (0.51–0.55) +0.12 (+0.06 to +0.26)             0.0000
   XJTU    coordinated_pct          5 0.43 (0.33–0.44) 0.49 (0.47–0.50) -0.07 (-0.17 to -0.05)             1.0000
   XJTU    coordinated_pct         10 0.48 (0.40–0.61) 0.49 (0.47–0.51) -0.02 (-0.08 to +0.10)             0.6125
   XJTU     voltage_freeze          1 0.98 (0.95–1.00) 0.38 (0.23–0.47) +0.59 (+0.53 to +0.77)             0.0000
```

## Gap 1: single-cycle rates (95 % CI)
```
dataset detector               attack  magnitude  rate    lo    hi
   HUST     twin clean (false alarms)          0 0.010 0.000 0.031
   HUST     twin      voltage_bias_mV         25 0.333 0.226 0.421
   HUST     twin      voltage_bias_mV         50 0.938 0.877 0.985
   HUST     twin     current_gain_pct          5 0.379 0.262 0.487
   HUST     twin     current_gain_pct         10 0.944 0.882 0.995
   HUST       m3 clean (false alarms)          0 0.010 0.000 0.031
   HUST       m3      voltage_bias_mV         25 0.221 0.133 0.308
   HUST       m3      voltage_bias_mV         50 0.815 0.718 0.908
   HUST       m3     current_gain_pct          5 0.262 0.174 0.349
   HUST       m3     current_gain_pct         10 0.882 0.759 0.964
   XJTU     twin clean (false alarms)          0 0.036 0.000 0.107
   XJTU     twin      voltage_bias_mV         25 0.054 0.000 0.107
   XJTU     twin      voltage_bias_mV         50 0.089 0.000 0.196
   XJTU     twin     current_gain_pct          5 0.018 0.000 0.054
   XJTU     twin     current_gain_pct         10 0.054 0.000 0.161
   XJTU       m3 clean (false alarms)          0 0.054 0.000 0.107
   XJTU       m3      voltage_bias_mV         25 0.018 0.000 0.054
   XJTU       m3      voltage_bias_mV         50 0.054 0.000 0.107
   XJTU       m3     current_gain_pct          5 0.036 0.000 0.071
   XJTU       m3     current_gain_pct         10 0.036 0.000 0.071
```

## Gap 1: multi-cycle detection over 5 cycles (95 % CI)
```
dataset             attack  magnitude  rate_5_cycles    lo    hi
   HUST              clean        0.0          0.014 0.000 0.042
   HUST    coordinated_pct        2.0          0.056 0.014 0.098
   HUST    coordinated_pct        5.0          0.755 0.615 0.888
   HUST    coordinated_pct       10.0          1.000 1.000 1.000
   HUST   current_gain_pct        1.0          0.000 0.000 0.000
   HUST   current_gain_pct        2.0          0.105 0.056 0.154
   HUST   current_gain_pct        5.0          0.839 0.699 0.958
   HUST   current_gain_pct       10.0          1.000 1.000 1.000
   HUST   current_gain_pct       25.0          1.000 1.000 1.000
   HUST current_offset_pct        0.5          0.077 0.000 0.161
   HUST current_offset_pct        1.0          0.469 0.266 0.678
   HUST current_offset_pct        2.0          0.860 0.692 0.979
   HUST current_offset_pct        5.0          1.000 1.000 1.000
   HUST    voltage_bias_mV        5.0          0.000 0.000 0.000
   HUST    voltage_bias_mV       10.0          0.126 0.063 0.196
   HUST    voltage_bias_mV       15.0          0.357 0.217 0.497
   HUST    voltage_bias_mV       25.0          0.790 0.636 0.930
   HUST    voltage_bias_mV       50.0          1.000 1.000 1.000
   HUST    voltage_bias_mV      100.0          1.000 1.000 1.000
   HUST    voltage_bias_mV      250.0          1.000 1.000 1.000
   HUST   voltage_drift_mV       10.0          0.000 0.000 0.000
   HUST   voltage_drift_mV       25.0          0.231 0.126 0.336
   HUST   voltage_drift_mV       50.0          0.804 0.664 0.930
   HUST   voltage_drift_mV      100.0          1.000 1.000 1.000
   HUST     voltage_freeze        1.0          1.000 1.000 1.000
   XJTU              clean        0.0          0.150 0.000 0.450
   XJTU    coordinated_pct        2.0          0.100 0.000 0.300
   XJTU    coordinated_pct        5.0          0.100 0.000 0.300
   XJTU    coordinated_pct       10.0          0.100 0.000 0.300
   XJTU   current_gain_pct        1.0          0.100 0.000 0.300
   XJTU   current_gain_pct        2.0          0.100 0.000 0.300
   XJTU   current_gain_pct        5.0          0.100 0.000 0.300
   XJTU   current_gain_pct       10.0          0.100 0.000 0.300
   XJTU   current_gain_pct       25.0          0.250 0.000 0.750
   XJTU current_offset_pct        0.5          0.200 0.000 0.600
   XJTU current_offset_pct        1.0          0.200 0.000 0.600
   XJTU current_offset_pct        2.0          0.200 0.000 0.600
   XJTU current_offset_pct        5.0          0.425 0.100 0.825
   XJTU    voltage_bias_mV        5.0          0.125 0.000 0.375
   XJTU    voltage_bias_mV       10.0          0.100 0.000 0.300
   XJTU    voltage_bias_mV       15.0          0.100 0.000 0.300
   XJTU    voltage_bias_mV       25.0          0.100 0.000 0.300
   XJTU    voltage_bias_mV       50.0          0.125 0.000 0.300
   XJTU    voltage_bias_mV      100.0          0.350 0.050 0.800
   XJTU    voltage_bias_mV      250.0          0.750 0.250 1.000
   XJTU   voltage_drift_mV       10.0          0.125 0.000 0.375
   XJTU   voltage_drift_mV       25.0          0.100 0.000 0.300
   XJTU   voltage_drift_mV       50.0          0.100 0.000 0.300
   XJTU   voltage_drift_mV      100.0          0.125 0.000 0.300
   XJTU     voltage_freeze        1.0          1.000 1.000 1.000
```

## Gap 1: M4 / M5 (95 % CI)
```
                        value     lo     hi
M4 AUC                  0.922  0.889  0.946
M4 false alarms         0.023  0.000  0.047
M4 detection            0.714  0.641  0.780
M5 family on alarms     0.971  0.956  0.983
M5 subsystem on alarms  0.963  0.950  0.977
```

## Option 1: five-fold cell-grouped CV over all Tier V cells (3 repeats), SOH
```
          cells  rmse_mean  rmse_sd  mae_mean  r2_mean  fixed_split_rmse  fixed_split_test_cells
dataset                                                                                         
Farasis      30      2.881    0.433     1.954    0.862             3.419                       6
HUST         77      0.788    0.022     0.588    0.988             1.203                      13
Stanford    139      1.180    0.104     0.662    0.978             1.443                      20
XJTU         39      1.065    0.058     0.783    0.962             0.714                       4
```

## Option 1: detection AUC on all timed cells (95 % CI)
```
dataset             attack  magnitude  cells  twin_auc  ekf_auc  twin_lo  ekf_lo  twin_hi  ekf_hi
   HUST    voltage_bias_mV         15     77     0.835    0.577    0.815   0.561    0.856   0.593
   HUST    voltage_bias_mV         25     77     0.945    0.690    0.931   0.670    0.959   0.712
   HUST    voltage_bias_mV         50     77     0.995    0.898    0.991   0.882    0.998   0.915
   HUST   voltage_drift_mV         25     77     0.781    0.572    0.758   0.556    0.805   0.590
   HUST   voltage_drift_mV         50     77     0.940    0.746    0.925   0.725    0.955   0.769
   HUST   current_gain_pct          2     77     0.731    0.511    0.705   0.507    0.758   0.516
   HUST   current_gain_pct          5     77     0.959    0.552    0.946   0.540    0.972   0.565
   HUST   current_gain_pct         10     77     0.996    0.655    0.993   0.634    0.999   0.676
   HUST current_offset_pct          1     77     0.828    0.504    0.795   0.500    0.860   0.508
   HUST current_offset_pct          2     77     0.955    0.521    0.943   0.514    0.966   0.530
   HUST    coordinated_pct          5     77     0.945    0.521    0.932   0.514    0.959   0.529
   HUST    coordinated_pct         10     77     0.994    0.585    0.990   0.571    0.997   0.602
   HUST     voltage_freeze          1     77     1.000    0.993    1.000   0.989    1.000   0.996
   XJTU    voltage_bias_mV         15     47     0.479    0.464    0.467   0.447    0.489   0.478
   XJTU    voltage_bias_mV         25     47     0.522    0.457    0.503   0.437    0.542   0.474
   XJTU    voltage_bias_mV         50     47     0.655    0.445    0.607   0.415    0.712   0.470
   XJTU   voltage_drift_mV         25     47     0.466    0.465    0.451   0.449    0.476   0.477
   XJTU   voltage_drift_mV         50     47     0.520    0.444    0.495   0.422    0.547   0.463
   XJTU   current_gain_pct          2     47     0.427    0.494    0.397   0.488    0.452   0.497
   XJTU   current_gain_pct          5     47     0.503    0.487    0.482   0.478    0.525   0.492
   XJTU   current_gain_pct         10     47     0.623    0.478    0.567   0.466    0.683   0.487
   XJTU current_offset_pct          1     47     0.659    0.563    0.616   0.532    0.712   0.603
   XJTU current_offset_pct          2     47     0.735    0.585    0.686   0.545    0.790   0.633
   XJTU    coordinated_pct          5     47     0.478    0.492    0.460   0.486    0.495   0.497
   XJTU    coordinated_pct         10     47     0.591    0.488    0.543   0.482    0.642   0.493
   XJTU     voltage_freeze          1     47     0.980    0.367    0.969   0.311    0.989   0.417
```

## Option 1: twin rates with thresholds from training folds
```
dataset             attack  magnitude  mean   std
   HUST              clean        0.0 0.011 0.001
   HUST    coordinated_pct        2.0 0.061 0.001
   HUST    coordinated_pct        5.0 0.515 0.003
   HUST    coordinated_pct       10.0 0.909 0.005
   HUST   current_gain_pct        1.0 0.027 0.002
   HUST   current_gain_pct        2.0 0.083 0.001
   HUST   current_gain_pct        5.0 0.610 0.007
   HUST   current_gain_pct       10.0 0.947 0.001
   HUST   current_gain_pct       25.0 0.999 0.001
   HUST current_offset_pct        0.5 0.029 0.002
   HUST current_offset_pct        1.0 0.159 0.001
   HUST current_offset_pct        2.0 0.504 0.009
   HUST current_offset_pct        5.0 0.937 0.005
   HUST    voltage_bias_mV        5.0 0.026 0.002
   HUST    voltage_bias_mV       10.0 0.075 0.003
   HUST    voltage_bias_mV       15.0 0.195 0.005
   HUST    voltage_bias_mV       25.0 0.521 0.008
   HUST    voltage_bias_mV       50.0 0.936 0.002
   HUST    voltage_bias_mV      100.0 1.000 0.000
   HUST    voltage_bias_mV      250.0 1.000 0.000
   HUST   voltage_drift_mV       10.0 0.027 0.002
   HUST   voltage_drift_mV       25.0 0.131 0.004
   HUST   voltage_drift_mV       50.0 0.526 0.004
   HUST   voltage_drift_mV      100.0 0.933 0.002
   HUST     voltage_freeze        1.0 1.000 0.000
   XJTU              clean        0.0 0.013 0.001
   XJTU    coordinated_pct        2.0 0.010 0.001
   XJTU    coordinated_pct        5.0 0.009 0.002
   XJTU    coordinated_pct       10.0 0.014 0.003
   XJTU   current_gain_pct        1.0 0.012 0.001
   XJTU   current_gain_pct        2.0 0.011 0.001
   XJTU   current_gain_pct        5.0 0.012 0.001
   XJTU   current_gain_pct       10.0 0.016 0.004
   XJTU   current_gain_pct       25.0 0.056 0.007
   XJTU current_offset_pct        0.5 0.014 0.003
   XJTU current_offset_pct        1.0 0.013 0.003
   XJTU current_offset_pct        2.0 0.019 0.001
   XJTU current_offset_pct        5.0 0.063 0.002
   XJTU    voltage_bias_mV        5.0 0.012 0.000
   XJTU    voltage_bias_mV       10.0 0.013 0.002
   XJTU    voltage_bias_mV       15.0 0.015 0.002
   XJTU    voltage_bias_mV       25.0 0.021 0.003
   XJTU    voltage_bias_mV       50.0 0.044 0.003
   XJTU    voltage_bias_mV      100.0 0.073 0.004
   XJTU    voltage_bias_mV      250.0 0.279 0.010
   XJTU   voltage_drift_mV       10.0 0.012 0.000
   XJTU   voltage_drift_mV       25.0 0.014 0.002
   XJTU   voltage_drift_mV       50.0 0.021 0.003
   XJTU   voltage_drift_mV      100.0 0.044 0.003
   XJTU     voltage_freeze        1.0 0.685 0.003
```

## Option 2: leave one protocol group out, SOH
```
dataset              group  cells  labelled_cycles  rmse     r2
   HUST             HUST-1      8            14617 0.714  0.991
   HUST            HUST-10      8            14556 0.882  0.985
   HUST             HUST-2      7            12542 0.822  0.987
   HUST             HUST-3      8            17605 0.894  0.985
   HUST             HUST-4      8            13495 0.693  0.991
   HUST             HUST-5      7            14575 0.823  0.988
   HUST             HUST-6      7            14134 0.712  0.991
   HUST             HUST-7      8            13325 0.613  0.992
   HUST             HUST-8      8            14963 0.667  0.992
   HUST             HUST-9      8            16310 0.636  0.993
   XJTU            XJTU-2C      8             3218 3.617  0.581
   XJTU            XJTU-3C     15             3742 8.444 -2.146
   XJTU          XJTU-R2.5      8             4608 4.067  0.493
   XJTU            XJTU-R3      8              945 5.070  0.032
   XJTU XJTU-Sim_satellite      8                0   NaN    NaN
```

## Option 2: leave one protocol group out, detection
```
dataset              group  cells  false_alarms  auc_voltage_bias_mV_25  ekf_auc_voltage_bias_mV_25  auc_current_gain_pct_5  ekf_auc_current_gain_pct_5  auc_coordinated_pct_5  ekf_auc_coordinated_pct_5
   HUST             HUST-1      8         0.000                   0.974                       0.731                   0.979                       0.583                  0.964                      0.544
   HUST            HUST-10      8         0.000                   0.900                       0.656                   0.930                       0.514                  0.911                      0.500
   HUST             HUST-2      7         0.000                   0.985                       0.737                   0.996                       0.630                  0.990                      0.586
   HUST             HUST-3      8         0.025                   0.974                       0.749                   0.992                       0.578                  0.985                      0.560
   HUST             HUST-4      8         0.033                   0.940                       0.744                   0.932                       0.589                  0.912                      0.558
   HUST             HUST-5      7         0.000                   0.967                       0.710                   0.983                       0.566                  0.975                      0.515
   HUST             HUST-6      7         0.000                   0.971                       0.673                   0.984                       0.558                  0.976                      0.530
   HUST             HUST-7      8         0.008                   0.907                       0.727                   0.927                       0.536                  0.911                      0.506
   HUST             HUST-8      8         0.025                   0.952                       0.603                   0.970                       0.480                  0.958                      0.480
   HUST             HUST-9      8         0.017                   0.931                       0.713                   0.978                       0.571                  0.964                      0.511
   XJTU            XJTU-2C      8         0.000                   0.582                       0.396                   0.520                       0.444                  0.484                      0.470
   XJTU            XJTU-3C     15         0.000                   0.563                       0.373                   0.573                       0.477                  0.479                      0.496
   XJTU          XJTU-R2.5      8         0.089                   0.478                       0.467                   0.431                       0.489                  0.427                      0.492
   XJTU            XJTU-R3      8         0.009                   0.445                       0.482                   0.437                       0.503                  0.435                      0.497
   XJTU XJTU-Sim_satellite      8         0.000                   0.570                       0.526                   0.503                       0.495                  0.496                      0.499
```

## Gap 4: runtime per cycle
Apple M5, 10 cores, Python 3.14.6, single process

```
         samples  cycle_min
dataset                    
HUST       667.0       55.7
XJTU      1000.0      107.0

                                HUST median ms  XJTU median ms  HUST p95 ms  XJTU p95 ms
M1 twin fit (2 history cycles)            2.14            3.13         2.71         3.86
M3 twin score                             4.05            5.22         5.19         6.68
M3 voltage limits                         0.01            0.01         0.01         0.02
Baseline ARX score                        0.19            0.30         0.23         0.36
Baseline EKF chi-square score            19.96           34.34        30.14        61.00
M2 SOH (features + prediction)           18.90           28.00        58.38        59.59
M6 bridged repair (15-min gap)            4.06            5.20         4.88         6.59
```

Detection delay implied by end-of-cycle scoring (attack at 30 % of the cycle):
```
         samples  cycle_min  single_cycle_delay_min  five_cycle_delay_h
dataset                                                                
HUST       667.0       55.7                    39.0                 4.4
XJTU      1000.0      107.0                    74.9                 8.4
```