# 25-cycle stealth drift and full-life gated refit (Notebook 48)

## Part A: drift on 30-cycle runs (rate 0 = clean runs; runs_detected is then the share of clean runs with any false alarm)
```
dataset  rate_mV_per_cycle strategy  runs  bias_after_25_mV  runs_detected  median_cycles_to_alarm  share_attacked_cycles_alarmed  rebaselines_per_run
   HUST                0.0    naive    39               0.0          0.051                     2.0                          0.029                  NaN
   HUST                0.0    gated    39               0.0          0.026                     9.0                          0.017                  NaN
   HUST                0.0  recover    39               0.0          0.051                     4.5                          0.003                0.179
   HUST                0.0   anchor    39               0.0          0.026                    21.0                          0.001                  NaN
   HUST                1.0    naive    39              25.0          0.051                     2.5                          0.026                  NaN
   HUST                1.0    gated    39              25.0          0.026                     2.0                          0.024                  NaN
   HUST                1.0  recover    39              25.0          0.026                     1.0                          0.006                0.051
   HUST                1.0   anchor    39              25.0          0.974                    13.0                          0.468                  NaN
   HUST                2.0    naive    39              50.0          0.077                     2.0                          0.021                  NaN
   HUST                2.0    gated    39              50.0          0.051                     2.0                          0.047                  NaN
   HUST                2.0  recover    39              50.0          0.051                     1.5                          0.025                0.154
   HUST                2.0   anchor    39              50.0          1.000                     7.0                          0.730                  NaN
   HUST                3.0    naive    39              75.0          0.154                     2.5                          0.071                  NaN
   HUST                3.0    gated    39              75.0          0.154                     3.5                          0.115                  NaN
   HUST                3.0  recover    39              75.0          0.154                     3.5                          0.087                0.462
   HUST                3.0   anchor    39              75.0          1.000                     5.0                          0.820                  NaN
   HUST                5.0    naive    39             125.0          0.385                     1.0                          0.252                  NaN
   HUST                5.0    gated    39             125.0          0.385                     2.0                          0.309                  NaN
   HUST                5.0  recover    39             125.0          0.385                     2.0                          0.281                1.513
   HUST                5.0   anchor    39             125.0          1.000                     2.0                          0.898                  NaN
   XJTU                0.0    naive    12               0.0          0.167                     0.0                          0.027                  NaN
   XJTU                0.0    gated    12               0.0          0.167                     0.0                          0.039                  NaN
   XJTU                0.0  recover    12               0.0          0.167                     0.0                          0.039                0.000
   XJTU                0.0   anchor    12               0.0          0.333                     6.0                          0.062                  NaN
   XJTU                1.0    naive    12              25.0          0.167                     0.0                          0.027                  NaN
   XJTU                1.0    gated    12              25.0          0.167                     0.0                          0.039                  NaN
   XJTU                1.0  recover    12              25.0          0.167                     0.0                          0.039                0.000
   XJTU                1.0   anchor    12              25.0          0.417                     4.0                          0.101                  NaN
   XJTU                2.0    naive    12              50.0          0.167                     0.0                          0.027                  NaN
   XJTU                2.0    gated    12              50.0          0.167                     0.5                          0.023                  NaN
   XJTU                2.0  recover    12              50.0          0.167                     0.5                          0.023                0.000
   XJTU                2.0   anchor    12              50.0          0.583                     6.0                          0.160                  NaN
   XJTU                3.0    naive    12              75.0          0.167                     0.0                          0.023                  NaN
   XJTU                3.0    gated    12              75.0          0.167                     0.5                          0.019                  NaN
   XJTU                3.0  recover    12              75.0          0.167                     0.5                          0.019                0.000
   XJTU                3.0   anchor    12              75.0          0.750                     6.0                          0.245                  NaN
   XJTU                5.0    naive    12             125.0          0.167                     4.0                          0.023                  NaN
   XJTU                5.0    gated    12             125.0          0.167                     4.0                          0.019                  NaN
   XJTU                5.0  recover    12             125.0          0.167                     4.0                          0.019                0.000
   XJTU                5.0   anchor    12             125.0          0.917                     4.0                          0.463                  NaN
```

## Part B: Tier C full life, clean (1 % thresholds of the gate's dataset: pooled or HUST)
```
              gate   dataset  cells  cycles     strategy  false_alarm  locked_out_share  cells_locked_at_end  rebaselines_per_100_cycles
       pooled gate      RWTH     15    2370        naive       0.0000               NaN                  NaN                         NaN
       pooled gate      RWTH     15    2370       anchor       0.0004               NaN                  NaN                         NaN
       pooled gate      RWTH     15    2370        gated       0.0000            0.0000               0.0000                         NaN
       pooled gate      RWTH     15    2370  recover K=3       0.0000            0.0000               0.0000                      0.0000
       pooled gate      RWTH     15    2370  recover K=5       0.0000            0.0000               0.0000                      0.0000
       pooled gate      RWTH     15    2370 recover K=10       0.0000            0.0000               0.0000                      0.0000
       pooled gate       SDU     15    5878        naive       0.0323               NaN                  NaN                         NaN
       pooled gate       SDU     15    5878       anchor       0.7178               NaN                  NaN                         NaN
       pooled gate       SDU     15    5878        gated       0.0279            0.0000               0.0000                         NaN
       pooled gate       SDU     15    5878  recover K=3       0.0279            0.0000               0.0000                      0.0000
       pooled gate       SDU     15    5878  recover K=5       0.0279            0.0000               0.0000                      0.0000
       pooled gate       SDU     15    5878 recover K=10       0.0279            0.0000               0.0000                      0.0000
       pooled gate   SNL_LFP     15   11893        naive       0.0002               NaN                  NaN                         NaN
       pooled gate   SNL_LFP     15   11893       anchor       0.0003               NaN                  NaN                         NaN
       pooled gate   SNL_LFP     15   11893        gated       0.0002            0.0000               0.0000                         NaN
       pooled gate   SNL_LFP     15   11893  recover K=3       0.0002            0.0000               0.0000                      0.0000
       pooled gate   SNL_LFP     15   11893  recover K=5       0.0002            0.0000               0.0000                      0.0000
       pooled gate   SNL_LFP     15   11893 recover K=10       0.0002            0.0000               0.0000                      0.0000
       pooled gate UL_Purdue     15    4447        naive       0.0000               NaN                  NaN                         NaN
       pooled gate UL_Purdue     15    4447       anchor       0.0000               NaN                  NaN                         NaN
       pooled gate UL_Purdue     15    4447        gated       0.0000            0.0000               0.0000                         NaN
       pooled gate UL_Purdue     15    4447  recover K=3       0.0000            0.0000               0.0000                      0.0000
       pooled gate UL_Purdue     15    4447  recover K=5       0.0000            0.0000               0.0000                      0.0000
       pooled gate UL_Purdue     15    4447 recover K=10       0.0000            0.0000               0.0000                      0.0000
strict (HUST) gate      RWTH     15    2370        naive       0.0624               NaN                  NaN                         NaN
strict (HUST) gate      RWTH     15    2370       anchor       0.2878               NaN                  NaN                         NaN
strict (HUST) gate      RWTH     15    2370        gated       0.1684            0.1333               0.0667                         NaN
strict (HUST) gate      RWTH     15    2370  recover K=3       0.0890            0.0000               0.0000                      2.0253
strict (HUST) gate      RWTH     15    2370  recover K=5       0.1084            0.0000               0.0000                      0.8439
strict (HUST) gate      RWTH     15    2370 recover K=10       0.1312            0.0468               0.0000                      0.4641
strict (HUST) gate       SDU     15    5878        naive       0.7683               NaN                  NaN                         NaN
strict (HUST) gate       SDU     15    5878       anchor       0.9641               NaN                  NaN                         NaN
strict (HUST) gate       SDU     15    5878        gated       0.9485            0.9517               1.0000                         NaN
strict (HUST) gate       SDU     15    5878  recover K=3       0.6065            0.3799               0.5333                     20.6363
strict (HUST) gate       SDU     15    5878  recover K=5       0.6540            0.5631               0.3333                     12.1980
strict (HUST) gate       SDU     15    5878 recover K=10       0.7019            0.6812               0.6667                      6.5158
strict (HUST) gate   SNL_LFP     15   11893        naive       0.0045               NaN                  NaN                         NaN
strict (HUST) gate   SNL_LFP     15   11893       anchor       0.0036               NaN                  NaN                         NaN
strict (HUST) gate   SNL_LFP     15   11893        gated       0.0036            0.1392               0.0667                         NaN
strict (HUST) gate   SNL_LFP     15   11893  recover K=3       0.0039            0.0000               0.0000                      0.1513
strict (HUST) gate   SNL_LFP     15   11893  recover K=5       0.0040            0.0000               0.0000                      0.1009
strict (HUST) gate   SNL_LFP     15   11893 recover K=10       0.0042            0.0050               0.0000                      0.0504
strict (HUST) gate UL_Purdue     15    4447        naive       0.0542               NaN                  NaN                         NaN
strict (HUST) gate UL_Purdue     15    4447       anchor       0.1558               NaN                  NaN                         NaN
strict (HUST) gate UL_Purdue     15    4447        gated       0.2341            0.2815               0.6000                         NaN
strict (HUST) gate UL_Purdue     15    4447  recover K=3       0.0461            0.0067               0.0000                      1.9789
strict (HUST) gate UL_Purdue     15    4447  recover K=5       0.0580            0.0286               0.0000                      1.2593
strict (HUST) gate UL_Purdue     15    4447 recover K=10       0.0717            0.0767               0.0000                      0.6971
```

## Cost of the recovery rule against the drift
```
dataset  rate_mV_per_cycle  K  runs_detected  share_attacked_cycles_alarmed  rebaselines_per_run
   HUST                2.0  3          0.051                          0.019                0.231
   HUST                2.0  5          0.051                          0.025                0.154
   HUST                2.0 10          0.051                          0.040                0.103
   HUST                3.0  3          0.154                          0.071                0.718
   HUST                3.0  5          0.154                          0.087                0.462
   HUST                3.0 10          0.154                          0.099                0.205
   XJTU                2.0  3          0.167                          0.023                0.000
   XJTU                2.0  5          0.167                          0.023                0.000
   XJTU                2.0 10          0.167                          0.023                0.000
   XJTU                3.0  3          0.167                          0.019                0.000
   XJTU                3.0  5          0.167                          0.019                0.000
   XJTU                3.0 10          0.167                          0.019                0.000
```