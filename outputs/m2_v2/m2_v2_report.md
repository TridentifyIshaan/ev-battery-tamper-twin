# M2 v2: SOH from voltage-aligned partial curves (real data)

Bundle v2; Notebook 05 cell split; test cells scored once.

## Model selection (validation)
```
 dataset             model  val_rmse  val_mae  val_r2      window_pts  fit_s
Stanford    Ridge (linear)     1.382    0.861   0.964  0 chg + 17 dis    0.5
Stanford Gradient boosting     1.014    0.709   0.981  0 chg + 17 dis    8.5
    HUST    Ridge (linear)     1.110    0.787   0.977 19 chg + 31 dis    1.6
    HUST Gradient boosting     0.696    0.499   0.991 19 chg + 31 dis   14.4
    XJTU    Ridge (linear)     3.114    2.423   0.707  12 chg + 9 dis    0.1
    XJTU Gradient boosting     1.270    0.987   0.951  12 chg + 9 dis    1.9
 Farasis    Ridge (linear)     5.675    4.400   0.444  0 chg + 20 dis    0.2
 Farasis Gradient boosting     2.781    1.728   0.867  0 chg + 20 dis    4.2
```

## Test results
```
 dataset             model  test_cells  test_cycles  rmse  rmse_ci95   mae     r2
 Farasis Gradient boosting           6         8730 7.929 2.20-12.56 4.023 -0.450
    HUST Gradient boosting          13        25998 1.203  0.74-1.54 0.894  0.974
Stanford Gradient boosting          20        15281 1.432  0.54-2.33 0.699  0.970
    XJTU Gradient boosting           4         2124 1.151  1.02-1.28 0.918  0.961
```

All test cells: RMSE 3.45 % (95 % CI 1.21-5.76), MAE 1.36 %, R² 0.801.

## Ablation (validation)
```
 dataset  partial window (reported) val RMSE  full curve (leaks capacity) val RMSE
 Farasis                               2.781                                 2.625
    HUST                               0.696                                 0.684
Stanford                               1.014                                 0.990
    XJTU                               1.270                                 1.244
```