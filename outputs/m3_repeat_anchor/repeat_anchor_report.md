# Archive repeat check and the anchor twin against the stealth drift (Notebook 44)

## Part 1: share flagged (test cells; clean rows are false alarms; Tier C at the stricter HUST/XJTU threshold)
```
check                                  two_cycle  archive_distance  archive_correlation
dataset          attack           gap                                                  
HUST             clean            0        0.005             0.019                0.016
                 replay           1        0.004             0.776                0.097
                                  4        0.012             0.511                0.032
                                  10       0.008             0.274                0.000
                                  24       0.000             0.363                0.002
                 replay+2mV noise 1        0.000             0.000                0.000
                                  4        0.000             0.000                0.000
                                  10       0.000             0.000                0.000
                                  24       0.000             0.000                0.000
Tier C RWTH      clean            0        0.000             0.000                0.000
Tier C SDU       clean            0        0.107             0.003                0.009
Tier C SNL_LFP   clean            0        0.000             0.570                0.189
Tier C UL_Purdue clean            0        0.000             0.000                0.000
XJTU             clean            0        0.009             0.000                0.000
                 replay           1        0.724             0.922                0.233
                                  4        0.004             0.942                0.250
                                  10       0.000             0.950                0.220
                                  24       0.000             0.917                0.236
                 replay+2mV noise 1        0.000             0.000                0.000
                                  4        0.000             0.000                0.000
                                  10       0.000             0.000                0.000
                                  24       0.000             0.000                0.000
```

## Part 2: stealth drift on HUST test runs (attack from position 4 for 5 cycles)
```
strategy  rate_mV_per_cycle  runs  bias_at_end_mV  share_runs_cusum5  share_cycles_single
   naive                0.0    78             0.0              0.038                0.013
   naive                1.0    78             5.0              0.026                0.010
   naive                2.0    78            10.0              0.038                0.018
   naive                3.0    78            15.0              0.051                0.038
   naive                5.0    78            25.0              0.308                0.238
   gated                0.0    78             0.0              0.000                0.000
   gated                1.0    78             5.0              0.013                0.008
   gated                2.0    78            10.0              0.026                0.015
   gated                3.0    78            15.0              0.038                0.033
   gated                5.0    78            25.0              0.295                0.200
  anchor                0.0    78             0.0              0.000                0.000
  anchor                1.0    78             5.0              0.000                0.008
  anchor                2.0    78            10.0              0.115                0.123
  anchor                3.0    78            15.0              0.359                0.267
  anchor                5.0    78            25.0              0.641                0.528
```