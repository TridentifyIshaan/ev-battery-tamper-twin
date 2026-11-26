# Fused open-loop detector: definition on validation cells (Notebook 45)

Repeat component: {"HUST": "repeat_distance", "XJTU": "repeat_distance", "pooled": "repeat_norm"} (fixed from Notebook 44; see the notebook for the hold-out caveat)

## Calibration (1 % union budget on clean validation cycles)
```
HUST: alpha 0.00190, union FPR 0.0057, per-component {"twin": 0.0019, "soc_check": 0.0019, "repeat": 0.0019}
XJTU: alpha 0.00309, union FPR 0.0092, per-component {"twin": 0.0031, "soc_check": 0.0031, "repeat": 0.0031}
pooled: alpha 0.00235, union FPR 0.0070, per-component {"twin": 0.0023, "soc_check": 0.0023, "repeat": 0.0023}
```

## Validation detection by attack (mean over magnitudes and onset modes)
```
                            auc_fused  auc_twin  auc_soc_check  auc_repeat  rate_fused
dataset attack                                                                        
HUST    coordinated_pct         0.998     0.999          0.894       0.006       0.975
        current_gain_pct        0.987     0.992          0.854       0.500       0.882
        current_offset_pct      0.978     0.981          0.872       0.500       0.922
        replay_v                0.974     0.754          0.729       0.947       0.687
        replay_vi               0.979     0.765          0.740       0.947       0.753
        replay_vi_noise2mV      0.757     0.765          0.759       0.086       0.460
        voltage_bias_mV         0.980     0.982          0.934       0.000       0.874
        voltage_drift_mV        0.992     0.993          0.937       0.000       0.944
        voltage_freeze          1.000     1.000          0.986       0.000       1.000
XJTU    coordinated_pct         0.708     0.711          0.794       0.194       0.129
        current_gain_pct        0.695     0.674          0.771       0.500       0.096
        current_offset_pct      0.732     0.737          0.804       0.500       0.150
        replay_v                0.998     0.659          0.693       0.998       0.976
        replay_vi               0.998     0.694          0.758       0.998       0.975
        replay_vi_noise2mV      0.670     0.693          0.759       0.441       0.238
        voltage_bias_mV         0.690     0.668          0.750       0.094       0.058
        voltage_drift_mV        0.703     0.719          0.751       0.088       0.068
        voltage_freeze          0.980     0.985          0.949       0.002       0.922
```