# Detection delay with sliding windows (Notebook 35)

Attack at 30 % of the cycle; thresholds at the stated per-cycle false-alarm rate on validation clean cycles; detected = alarm after the onset.

## HUST: mean detection and median delay over the attacks
```
dataset  detector  target_fa  clean_fa_test  detected  median_delay_min
   HUST     cusum      0.005          0.010     0.883            26.633
   HUST     cusum      0.010          0.015     0.903            25.650
   HUST     cusum      0.020          0.026     0.914            25.050
   HUST     cusum      0.050          0.062     0.940            23.450
   HUST     cusum      0.100          0.123     0.957            21.250
   HUST     cusum      0.200          0.246     0.976            17.417
   HUST cycle_end      0.005          0.010     0.883            38.200
   HUST cycle_end      0.010          0.015     0.903            38.067
   HUST cycle_end      0.020          0.026     0.914            38.217
   HUST cycle_end      0.050          0.062     0.940            38.217
   HUST cycle_end      0.100          0.123     0.957            38.233
   HUST cycle_end      0.200          0.246     0.976            38.467
   HUST       w10      0.005          0.021     0.423            14.733
   HUST       w10      0.010          0.021     0.424            14.717
   HUST       w10      0.020          0.021     0.428            14.383
   HUST       w10      0.050          0.051     0.527            14.567
   HUST       w10      0.100          0.072     0.574            13.817
   HUST       w10      0.200          0.169     0.660            13.150
   HUST       w20      0.005          0.010     0.426            23.808
   HUST       w20      0.010          0.021     0.451            23.558
   HUST       w20      0.020          0.026     0.472            22.567
   HUST       w20      0.050          0.067     0.508            20.442
   HUST       w20      0.100          0.113     0.560            20.317
   HUST       w20      0.200          0.190     0.625            17.000
   HUST        w5      0.005          0.000     0.454            14.067
   HUST        w5      0.010          0.015     0.500            13.233
   HUST        w5      0.020          0.021     0.529            12.600
   HUST        w5      0.050          0.036     0.598            11.900
   HUST        w5      0.100          0.077     0.703            11.067
   HUST        w5      0.200          0.174     0.817            10.150
```

## XJTU
```
dataset  detector  target_fa  clean_fa_test  detected  median_delay_min
   XJTU     cusum      0.005          0.000     0.158            46.341
   XJTU     cusum      0.010          0.000     0.158            45.281
   XJTU     cusum      0.020          0.018     0.176            44.194
   XJTU     cusum      0.050          0.161     0.283            39.861
   XJTU     cusum      0.100          0.232     0.321            38.724
   XJTU     cusum      0.200          0.375     0.513            39.341
   XJTU cycle_end      0.005          0.000     0.158            49.904
   XJTU cycle_end      0.010          0.000     0.158            49.904
   XJTU cycle_end      0.020          0.018     0.176            50.783
   XJTU cycle_end      0.050          0.161     0.283            50.203
   XJTU cycle_end      0.100          0.232     0.321            51.940
   XJTU cycle_end      0.200          0.375     0.513            55.105
   XJTU       w10      0.005          0.036     0.196            43.572
   XJTU       w10      0.010          0.071     0.202            43.422
   XJTU       w10      0.020          0.071     0.214            43.100
   XJTU       w10      0.050          0.143     0.260            39.215
   XJTU       w10      0.100          0.214     0.324            41.526
   XJTU       w10      0.200          0.429     0.541            40.712
   XJTU       w20      0.005          0.071     0.209            48.497
   XJTU       w20      0.010          0.071     0.235            48.100
   XJTU       w20      0.020          0.071     0.240            47.777
   XJTU       w20      0.050          0.071     0.258            46.720
   XJTU       w20      0.100          0.196     0.342            42.774
   XJTU       w20      0.200          0.464     0.589            37.298
   XJTU        w5      0.005          0.054     0.161            40.277
   XJTU        w5      0.010          0.071     0.184            38.620
   XJTU        w5      0.020          0.089     0.212            38.572
   XJTU        w5      0.050          0.161     0.235            38.497
   XJTU        w5      0.100          0.196     0.342            38.572
   XJTU        w5      0.200          0.411     0.474            41.302
```

## Per attack at 1 % target false alarms
```
                                   detected                             median_delay_min                               
detector                              cusum cycle_end   w10   w20    w5            cusum cycle_end    w10    w20     w5
dataset attack           magnitude                                                                                     
HUST    coordinated_pct  5.0           0.82      0.82  0.18  0.06  0.52            37.28     38.07  38.07  41.44  38.23
        current_gain_pct 5.0           0.88      0.88  0.21  0.08  0.54            36.92     37.93  38.07  41.32  38.23
                         10.0          1.00      1.00  0.61  0.30  0.94            35.15     38.47  37.65  34.33  36.17
        voltage_bias_mV  25.0          0.81      0.81  0.18  0.54  0.07            17.43     37.88  10.84  16.02   7.90
                         50.0          1.00      1.00  0.71  0.85  0.40            11.25     38.47  10.32  13.82   6.47
        voltage_drift_mV 50.0          0.81      0.81  0.08  0.33  0.03            25.65     37.90  11.60  23.56   9.39
        voltage_freeze   1.0           1.00      1.00  1.00  1.00  1.00            14.00     38.47  14.72  15.40  13.23
XJTU    coordinated_pct  5.0           0.00      0.00  0.09  0.07  0.07              NaN       NaN  43.57  48.50  40.60
        current_gain_pct 5.0           0.02      0.02  0.09  0.09  0.07            49.90     49.90  43.57  48.57  38.60
                         10.0          0.02      0.02  0.11  0.14  0.09            45.63     49.90  43.10  47.54  38.62
        voltage_bias_mV  25.0          0.02      0.02  0.09  0.11  0.07            44.19     49.90  43.57  48.10  39.45
                         50.0          0.05      0.05  0.11  0.14  0.09            43.03     50.20  43.10  42.97  38.57
        voltage_drift_mV 50.0          0.02      0.02  0.09  0.11  0.09            45.63     49.90  43.42  48.10  38.62
        voltage_freeze   1.0           0.98      0.98  0.84  0.98  0.80            44.94     74.32  41.33  43.19  37.26
```