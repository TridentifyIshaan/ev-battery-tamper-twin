# M4 v2 / M5 v2 on real data

Cell-grouped CV (train+val cells): M4 AUC 0.927, false alarms 0.050, detection 0.720; M5 family 0.757, origin 0.772.

## Test
M4: {'balanced_accuracy': 0.8458017676767677, 'auc': 0.9220483719773493, 'false_alarm_rate': 0.022727272727272728, 'detection_rate': 0.7143308080808081}
M5: {'family_balanced_acc_all_attacks': 0.7991973304473304, 'family_acc_all_attacks': 0.7642045454545454, 'origin_acc_all_attacks': 0.7765151515151515, 'family_acc_on_alarms': 0.9705603038936372, 'origin_acc_on_alarms': 0.9629629629629629, 'alarmed_attacked_cycles': 1053, 'attacked_cycles': 3168}

```
                              M4 detected  origin correct
attack             magnitude                             
coordinated_pct    2.0              0.500           0.652
                   5.0              0.856           0.909
                   10.0             0.909           0.894
current_gain_pct   1.0              0.295           0.409
                   2.0              0.561           0.189
                   5.0              0.856           0.303
                   10.0             0.902           0.720
                   25.0             0.992           0.947
current_offset_pct 0.5              0.364           0.841
                   1.0              0.697           1.000
                   2.0              0.886           0.992
                   5.0              0.917           1.000
voltage_bias_mV    5.0              0.144           0.394
                   10.0             0.356           0.705
                   15.0             0.621           0.818
                   25.0             0.826           0.955
                   50.0             0.947           0.992
                   100.0            0.992           1.000
                   250.0            1.000           1.000
voltage_drift_mV   10.0             0.197           0.386
                   25.0             0.576           0.758
                   50.0             0.803           0.871
                   100.0            0.947           0.902
voltage_freeze     1.0              1.000           1.000
```

Two-view agreement (clean + alarmed): 0.295
```
origin
CAN_BUS_COMM      1.000
COORDINATED       0.009
NORMAL            0.705
SENSOR_CURRENT    0.084
SENSOR_VOLTAGE    0.209
```

## Permutation importance (M4, test AUC)
```
             feature  importance
        res_shift_mV      0.2379
res_slope_mV_per_min      0.0520
         res_shift_z      0.0482
    res_corr_current      0.0388
       res_std_ratio      0.0382
                twin      0.0368
                 arx      0.0134
     res_corr_charge      0.0127
    twin_fit_rmse_mV      0.0116
         v_std_ratio      0.0056
              limits      0.0007
```