# M2 v2: SOH from voltage-aligned partial curves (real data)

Bundle v2; Notebook 05 cell split; test cells scored once.

## Model selection (validation)
```
 dataset             model  val_rmse  val_mae  val_r2      window_pts  fit_s
Stanford    Ridge (linear)     1.362    0.863   0.965  0 chg + 17 dis    0.4
Stanford Gradient boosting     1.062    0.736   0.979  0 chg + 17 dis    9.6
    HUST    Ridge (linear)     1.110    0.787   0.977 19 chg + 31 dis    1.4
    HUST Gradient boosting     0.696    0.499   0.991 19 chg + 31 dis   14.9
    XJTU    Ridge (linear)     1.071    0.820   0.957 14 chg + 31 dis    0.2
    XJTU Gradient boosting     0.715    0.557   0.981 14 chg + 31 dis   11.2
 Farasis    Ridge (linear)     7.064    5.106  -1.829  0 chg + 25 dis    0.2
 Farasis Gradient boosting     3.385    2.008   0.350  0 chg + 25 dis    8.0
```

## Test results
```
 dataset             model  test_cells  test_cycles  rmse rmse_ci95 rmse_5seeds   mae    r2  ICA_baseline_rmse  ICA_baseline_r2
 Farasis Gradient boosting           6         4273 3.141 1.06-8.77 3.18 ± 0.05 2.214 0.723              7.512           -0.584
    HUST Gradient boosting          13        25998 1.203 0.74-1.54 1.21 ± 0.01 0.894 0.974              2.306            0.906
Stanford Gradient boosting          20        15280 1.443 0.53-2.34 1.42 ± 0.03 0.709 0.970              2.207            0.929
    XJTU Gradient boosting           4         1506 0.714 0.39-0.93 0.71 ± 0.00 0.567 0.984              2.142            0.858
```

All test cells: RMSE 1.55 % (95 % CI 1.03-2.02), MAE 0.94 %, R² 0.961.

## Ablation (validation)
```
 dataset  partial window (reported) val RMSE  full curve (leaks capacity) val RMSE
 Farasis                               3.385                                 0.885
    HUST                               0.696                                 0.684
Stanford                               1.062                                 0.941
    XJTU                               0.715                                 0.516
```