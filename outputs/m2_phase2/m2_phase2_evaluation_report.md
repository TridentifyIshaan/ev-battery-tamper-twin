# Model M2 Phase II: Deep Learning & State-Space Models Benchmark Report

## 1. Data
- Windows: 4120 train / 440 val / 430 test (512 samples x [V, I, T, dt]), split by cell (no cell in two splits).
- Label: per-window SOH = discharge capacity of the window's cycle / the cell's initial capacity (median of its first 5 complete cycles).
- Test-label range: 50.2-120.0% SOH (median 93.0%).

## 2. Performance on Held-Out Test Cells
|                                   |    mae |    rmse |   mape |     r2 |   sigma_mean |   coverage_95 |   latency_ms_per_window |   param_count |   peak_ram_mb |   total_test_windows |
|:----------------------------------|-------:|--------:|-------:|-------:|-------------:|--------------:|------------------------:|--------------:|--------------:|---------------------:|
| TCN (Family A)                    | 6.9135 | 10.0455 | 7.7358 | 0.141  |        7.761 |         91.63 |                   0.401 |        240035 |        2689.8 |                  430 |
| Bi-LSTM + Attention (Family B)    | 7.7481 | 10.3286 | 8.7923 | 0.0919 |       12.182 |         95.35 |                   0.118 |        151939 |        2689.8 |                  430 |
| Mamba SSM (Family C - Novelty)    | 6.9556 |  9.8942 | 7.8466 | 0.1667 |        8.581 |         92.56 |                   5.556 |        100803 |        2689.8 |                  430 |
| Random Forest (window statistics) | 5.5845 |  8.2436 | 6.1554 | 0.4215 |      nan     |        nan    |                   0.257 |        221456 |        2758.2 |                  430 |

## 3. Notes
- The Random Forest baseline uses per-window statistics of the same windows and labels.
- coverage_95 is the share of test windows whose true SOH lies inside the model's predicted 95 % interval (well calibrated = about 95 %).