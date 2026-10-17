# M6 v2: voltage reconstruction on real test cells

Median RMSE over the gap (mV); `bridged_beats_interp` = share of gaps where the bridged twin beats interpolation.
```
               interpolation  hold_last  twin_causal  twin_bridged  bridged_beats_interp
dataset gap_s                                                                           
HUST    60               0.3        5.1          4.6           0.6                 0.375
        300             15.7       50.7         19.6           8.4                 0.538
        900            153.5      276.9         38.9          33.3                 1.000
        1800           142.8      362.5         35.0          29.8                 1.000
XJTU    60               0.0        0.0          0.6           0.1                 0.281
        300              0.1        0.0          2.8           0.9                 0.312
        900              3.0        1.0         15.4           5.3                 0.469
        1800           187.6      260.4         39.0          34.4                 0.969
```

Gaps with changing load:
```
       interpolation  hold_last  twin_causal  twin_bridged
gap_s                                                     
60              29.8       75.2         29.3          20.9
300             31.0       80.8         33.9          19.2
900            148.8      270.0         38.9          33.2
1800           148.1      316.1         38.8          34.5
```