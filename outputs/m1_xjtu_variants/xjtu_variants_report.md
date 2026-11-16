# More twin variants for the XJTU knee (Notebook 38)

## Validation sweep (mean AUC, XJTU validation cells)
```
                      variant  val_auc  fit_rmse_mV
           slow RC + knee fix    0.763       47.174
       knee fix (Notebook 22)    0.759       47.119
             R0(q) + knee fix    0.749       23.920
slow RC (30, 60, 300, 1200 s)    0.737       44.364
               fast + slow RC    0.735       44.268
   R0(q) + slow RC + knee fix    0.732       33.036
                   hysteresis    0.700       31.533
                        R0(q)    0.697       23.627
                 current twin    0.689       47.698
          anchored + knee fix    0.670       46.295
             40 knots + R0(q)    0.649       26.600
     anchored at end of cycle    0.624       46.068
                   ridge 1e-2    0.521      644.792
```

Chosen on validation: **slow RC + knee fix**.

## Test (XJTU test cells, Tier C control, HUST)
```
                            xjtu_auc_30pct  xjtu_auc_start  xjtu_auc_random  xjtu_clean_fa  tier_c_fa_strict  xjtu_fit_rmse_mV  hust_mean_auc  hust_clean_fa
current twin                         0.600           0.660            0.575          0.000             0.008            49.027          0.836          0.015
knee fix (Notebook 22)               0.644           0.685            0.617          0.054             0.046            48.705          0.895          0.051
chosen: slow RC + knee fix           0.687           0.685            0.653          0.018             0.035            47.755          0.697          0.000
```