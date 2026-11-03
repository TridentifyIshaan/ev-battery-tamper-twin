# Persistent attacks and the twin refit on consecutive cycles (Notebook 26)

Consecutive-cycle bundle: 17 test cells, 102 runs of up to 10 consecutive cycles.
Attack from regular position 4 of each run on; onset-free twin score (align `none`); thresholds at 1 % false alarms on clean validation runs.
`any-of-5`: share of runs with at least one single-cycle alarm in the first 5 attacked cycles; `CUSUM-5`: 5-cycle CUSUM.
Rows with attack `clean` give the corresponding false-alarm rates.

```
dataset             attack  magnitude  oracle any-of-5  naive any-of-5  gated any-of-5  anchor any-of-5  gated+anchor any-of-5  oracle CUSUM-5  naive CUSUM-5  gated CUSUM-5  anchor CUSUM-5
   HUST              clean        0.0            0.026           0.026           0.000            0.000                  0.000           0.038          0.038          0.000           0.000
   HUST    coordinated_pct        5.0            1.000           1.000           1.000            0.974                  1.000           1.000          0.936          1.000           0.974
   HUST    coordinated_pct       10.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   HUST   current_gain_pct        5.0            1.000           1.000           1.000            1.000                  1.000           1.000          0.949          1.000           1.000
   HUST   current_gain_pct       10.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   HUST current_offset_pct        2.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   HUST    voltage_bias_mV       25.0            1.000           0.987           0.923            0.923                  0.923           1.000          0.705          0.923           0.936
   HUST    voltage_bias_mV       50.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   HUST   voltage_drift_mV       50.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   HUST     voltage_freeze        1.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   XJTU              clean        0.0            0.000           0.000           0.000            0.000                  0.000           0.111          0.111          0.000           0.222
   XJTU    coordinated_pct        5.0            0.292           0.167           0.167            0.083                  0.250           0.111          0.000          0.111           0.333
   XJTU    coordinated_pct       10.0            0.667           0.375           0.333            0.208                  0.417           0.556          0.111          0.111           0.556
   XJTU   current_gain_pct        5.0            0.292           0.167           0.167            0.083                  0.250           0.111          0.000          0.111           0.333
   XJTU   current_gain_pct       10.0            0.625           0.333           0.333            0.208                  0.417           0.556          0.111          0.111           0.556
   XJTU current_offset_pct        2.0            0.750           0.375           0.375            0.208                  0.542           0.778          0.111          0.111           0.778
   XJTU    voltage_bias_mV       25.0            0.208           0.000           0.000            0.083                  0.083           0.222          0.111          0.000           0.222
   XJTU    voltage_bias_mV       50.0            0.542           0.042           0.042            0.292                  0.333           0.444          0.111          0.111           0.667
   XJTU   voltage_drift_mV       50.0            0.542           0.042           0.042            0.292                  0.333           0.444          0.111          0.111           0.667
   XJTU     voltage_freeze        1.0            1.000           1.000           1.000            1.000                  1.000           1.000          0.889          1.000           1.000
```