# Which voltage regions drive the SoH estimate (Notebook 33)

Permutation importance (increase of test RMSE in percentage points) of the Q(V) window features of the gradient-boosting SoH model, grouped by voltage.

## By segment
```
 dataset   segment  importance_pp
Stanford discharge           9.91
Stanford    scalar           0.67
    HUST    charge           8.34
    HUST discharge           0.23
    HUST    scalar           1.89
    XJTU    charge           4.91
    XJTU discharge           3.25
    XJTU    scalar           0.27
 Farasis discharge           4.15
 Farasis    scalar           0.24
```

## By voltage: peak and thirds of the window
```
 dataset   segment  peak_voltage_V  peak_importance_pp     window_V  share_low_third  share_mid_third  share_high_third
Stanford discharge           3.205               6.146 2.97 to 3.36            0.083            0.845             0.072
    HUST    charge           3.440               7.498 3.00 to 3.44            0.016            0.011             0.973
    HUST discharge           2.340               0.014 2.29 to 3.05            0.315            0.396             0.289
    XJTU    charge           4.056               1.068 3.72 to 4.06            0.389            0.050             0.560
    XJTU discharge           3.639               1.141 2.83 to 3.64            0.016            0.021             0.962
 Farasis discharge           3.528               1.211 3.06 to 3.69            0.060            0.128             0.811
```