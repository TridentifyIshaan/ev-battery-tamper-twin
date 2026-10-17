# M2 v2: SOH from voltage-aligned partial curves (real data)

Bundle v2; Notebook 05 cell split; test cells scored once.

## Model selection (validation)
```
 dataset             model  val_rmse  val_mae  val_r2      window_pts  fit_s
Stanford    Ridge (linear)     1.362    0.863   0.965  0 chg + 17 dis    0.5
Stanford Gradient boosting     1.062    0.736   0.979  0 chg + 17 dis    8.1
Stanford     1D CNN (deep)     1.394    0.927   0.964  0 chg + 17 dis   18.8
    HUST    Ridge (linear)     1.110    0.787   0.977 19 chg + 31 dis    1.6
    HUST Gradient boosting     0.696    0.499   0.991 19 chg + 31 dis   23.2
    HUST     1D CNN (deep)     0.823    0.637   0.987 19 chg + 31 dis   46.3
    XJTU    Ridge (linear)     1.071    0.820   0.957 14 chg + 31 dis    0.1
    XJTU Gradient boosting     0.715    0.557   0.981 14 chg + 31 dis   14.6
    XJTU     1D CNN (deep)     0.756    0.563   0.979 14 chg + 31 dis    7.1
 Farasis    Ridge (linear)     7.064    5.106  -1.829  0 chg + 25 dis    0.1
 Farasis Gradient boosting     3.385    2.008   0.350  0 chg + 25 dis    8.3
 Farasis     1D CNN (deep)     1.865    0.944   0.803  0 chg + 25 dis   10.8
```

## Test results
```
 dataset             model  test_cells  test_cycles  rmse rmse_ci95 rmse_5seeds   mae    r2  ICA_baseline_rmse  ICA_baseline_r2  CNN_rmse  CNN_r2
 Farasis     1D CNN (deep)           6         4273 3.419 0.83-7.78 3.21 ± 0.23 2.491 0.672              7.512           -0.584     3.419   0.672
    HUST Gradient boosting          13        25998 1.203 0.74-1.54 1.21 ± 0.01 0.894 0.974              2.306            0.906     1.371   0.967
Stanford Gradient boosting          20        15280 1.443 0.53-2.34 1.42 ± 0.03 0.709 0.970              2.207            0.929     2.020   0.941
    XJTU Gradient boosting           4         1506 0.714 0.39-0.93 0.71 ± 0.00 0.567 0.984              2.142            0.858     1.321   0.946
```

All test cells: RMSE 1.60 % (95 % CI 1.02-2.12), MAE 0.97 %, R² 0.958.

## Cross-dataset transfer (train on one dataset, test on another)
```
train on  test on   rmse    mae      r2  in-dataset rmse  feature coverage on target
Stanford     HUST  9.984  8.167  -0.760            1.203                       0.952
    HUST Stanford 14.675 13.173  -2.119            1.443                       0.343
    XJTU  Farasis 15.562 14.374  -5.798            3.419                       0.995
 Farasis     XJTU 28.801 28.043 -24.708            0.714                       1.000
```

## Ablation (validation)
```
 dataset             model  partial window (reported) val RMSE  full curve (leaks capacity) val RMSE
 Farasis Gradient boosting                               3.385                                 0.885
    HUST Gradient boosting                               0.696                                 0.684
Stanford Gradient boosting                               1.062                                 0.941
    XJTU Gradient boosting                               0.715                                 0.516
```