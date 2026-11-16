# More cycles per cell and a drive-like dataset (Notebook 29)

## Cycle counts (clean test cycles)
```
         cells  cycles
dataset               
HUST        13     624
XJTU         4     182
```

## Consecutive-cycle bundle: mean AUC over the key settings
```
mode              fixed30  start  random  earlier
dataset detector                                 
HUST    arx         0.498  0.507   0.498    0.505
        ekf         0.680  0.712   0.645    0.719
        limits      0.606  0.647   0.568    0.649
        twin        0.993  0.997   0.970    0.997
XJTU    arx         0.485  0.486   0.483    0.486
        ekf         0.492  0.504   0.490    0.504
        limits      0.586  0.615   0.551    0.624
        twin        0.580  0.637   0.572    0.644
```

## Clean false alarms at the validation thresholds
```
dataset    HUST   XJTU
detector              
arx       0.010  0.011
ekf       0.018  0.011
limits    0.005  0.022
twin      0.013  0.011
```

## AUC with the attack from the first sample
```
detector                               arx   ekf  limits  twin
dataset attack             magnitude                          
HUST    coordinated_pct    5.0        0.48  0.57    0.59  1.00
                           10.0       0.46  0.67    0.80  1.00
        current_gain_pct   2.0        0.49  0.53    0.50  0.99
                           5.0        0.49  0.60    0.50  1.00
                           10.0       0.48  0.74    0.50  1.00
        current_offset_pct 1.0        0.50  0.52    0.50  1.00
                           2.0        0.50  0.54    0.50  1.00
        voltage_bias_mV    15.0       0.50  0.70    0.47  0.97
                           25.0       0.49  0.85    0.97  1.00
                           50.0       0.49  0.96    1.00  1.00
        voltage_drift_mV   50.0       0.51  0.87    0.98  1.00
        voltage_freeze     1.0        0.70  0.99    0.46  1.00
XJTU    coordinated_pct    5.0        0.50  0.50    0.53  0.59
                           10.0       0.50  0.50    0.69  0.65
        current_gain_pct   2.0        0.50  0.50    0.50  0.54
                           5.0        0.50  0.51    0.50  0.60
                           10.0       0.51  0.51    0.50  0.67
        current_offset_pct 1.0        0.50  0.50    0.50  0.60
                           2.0        0.50  0.50    0.50  0.69
        voltage_bias_mV    15.0       0.50  0.50    0.52  0.52
                           25.0       0.50  0.50    0.90  0.58
                           50.0       0.50  0.50    0.95  0.64
        voltage_drift_mV   50.0       0.50  0.50    0.84  0.57
        voltage_freeze     1.0        0.32  0.54    0.44  1.00
```

## XJTU random-walk cells (8 cells, two folds): mean AUC by onset
```
mode      fixed30  start  random  earlier
detector                                 
arx         0.529  0.524   0.522    0.524
ekf         0.530  0.522   0.521    0.524
limits      0.640  0.657   0.592    0.658
twin        0.629  0.698   0.605    0.716
```

Clean false alarms: {"twin": 0.021, "ekf": 0.013, "arx": 0.011, "limits": 0.024}

```
detector                       arx   ekf  limits  twin
attack             magnitude                          
coordinated_pct    5.0        0.49  0.49    0.55  0.61
                   10.0       0.48  0.49    0.80  0.76
current_gain_pct   2.0        0.49  0.50    0.50  0.53
                   5.0        0.49  0.50    0.50  0.62
                   10.0       0.47  0.50    0.50  0.77
current_offset_pct 1.0        0.50  0.50    0.50  0.70
                   2.0        0.50  0.50    0.50  0.86
voltage_bias_mV    15.0       0.50  0.50    0.89  0.52
                   25.0       0.50  0.50    0.90  0.60
                   50.0       0.50  0.54    0.91  0.81
voltage_drift_mV   50.0       0.50  0.51    0.90  0.59
voltage_freeze     1.0        0.86  0.74    0.44  1.00
```

RW cells: 8; complete cycles 1983 of 1983; capacity values 1983.