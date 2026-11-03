# Persistent attacks and the twin refit (Notebook 20)

Attack from regular stored position 4 on; onset-free twin score (align `none`); thresholds at 1 % false alarms on clean validation runs.
`any-of-5`: share of runs with at least one single-cycle alarm in the first 5 attacked cycles; `CUSUM-5`: 5-cycle CUSUM.
Rows with attack `clean` give the corresponding false-alarm rates.

```
dataset             attack  magnitude  oracle any-of-5  naive any-of-5  gated any-of-5  anchor any-of-5  gated+anchor any-of-5  oracle CUSUM-5  naive CUSUM-5  gated CUSUM-5  anchor CUSUM-5
   HUST              clean        0.0            0.231           0.231           0.000            0.000                  0.000           0.077          0.077          0.231           0.077
   HUST    coordinated_pct        5.0            0.923           0.769           0.000            0.000                  0.000           1.000          0.538          0.615           0.077
   HUST    coordinated_pct       10.0            1.000           1.000           0.000            0.000                  0.000           1.000          1.000          1.000           0.615
   HUST   current_gain_pct        5.0            0.923           0.769           0.000            0.000                  0.000           1.000          0.615          0.615           0.308
   HUST   current_gain_pct       10.0            1.000           1.000           0.000            0.000                  0.000           1.000          1.000          1.000           0.692
   HUST current_offset_pct        2.0            1.000           1.000           0.000            0.000                  0.000           1.000          1.000          1.000           0.538
   HUST    voltage_bias_mV       25.0            0.923           0.615           0.000            0.000                  0.000           0.923          0.538          0.538           0.462
   HUST    voltage_bias_mV       50.0            1.000           1.000           0.308            0.308                  0.308           1.000          1.000          1.000           1.000
   HUST   voltage_drift_mV       50.0            1.000           1.000           0.308            0.308                  0.308           1.000          1.000          1.000           1.000
   HUST     voltage_freeze        1.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
   XJTU              clean        0.0            0.000           0.000           0.000            0.000                  0.000           0.000          0.000          0.000           0.000
   XJTU    coordinated_pct        5.0            0.000           0.000           0.000            0.000                  0.000           0.750          0.000          0.000           0.250
   XJTU    coordinated_pct       10.0            0.500           0.500           0.250            0.000                  0.250           1.000          0.250          0.250           0.750
   XJTU   current_gain_pct        5.0            0.000           0.000           0.000            0.000                  0.000           0.750          0.000          0.000           0.250
   XJTU   current_gain_pct       10.0            0.500           0.500           0.250            0.000                  0.250           1.000          0.500          0.250           0.750
   XJTU current_offset_pct        2.0            0.750           0.500           0.250            0.000                  0.250           1.000          0.750          0.250           0.750
   XJTU    voltage_bias_mV       25.0            0.000           0.000           0.000            0.000                  0.000           0.000          0.000          0.000           0.000
   XJTU    voltage_bias_mV       50.0            0.000           0.000           0.000            0.000                  0.000           0.250          0.000          0.000           0.250
   XJTU   voltage_drift_mV       50.0            0.000           0.000           0.000            0.000                  0.000           0.250          0.000          0.000           0.250
   XJTU     voltage_freeze        1.0            1.000           1.000           1.000            1.000                  1.000           1.000          1.000          1.000           1.000
```