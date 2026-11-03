# Stronger detection baselines (Notebook 23)

Onset-free protocol of Notebook 19; thresholds at 1 % false alarms on clean validation cycles.

## Validation tuning (mean AUC, start and random onsets)
```
detector     setting  HUST  XJTU  mean
     EKF  q0.0001_r1 0.754 0.539 0.647
     EKF q0.0001_r10 0.763 0.549 0.656
     EKF   q0.001_r1 0.669 0.501 0.585
     EKF  q0.001_r10 0.718 0.519 0.618
     EKF    q0.01_r1 0.503 0.494 0.498
     EKF   q0.01_r10 0.641 0.497 0.569
bias EKF    q1e-3_r1 0.659 0.563 0.611
bias EKF   q1e-3_r10 0.742 0.632 0.687
```

Chosen EKF: `q0.0001_r10`; chosen bias EKF: `q1e-3_r10`.

## Test: mean AUC over key settings
```
mode                      fixed30  start  random  earlier
dataset detector                                         
HUST    EKF (original)      0.626  0.658   0.606    0.671
        EKF (tuned)         0.820  0.776   0.765    0.791
        SoC check           0.889  0.959   0.821    0.960
        Twin (proposed)     0.935  0.864   0.861    0.865
        bias EKF (tuned)    0.807  0.820   0.741    0.824
        isolation forest    0.720  0.786   0.675    0.781
XJTU    EKF (original)      0.477  0.484   0.478    0.484
        EKF (tuned)         0.536  0.537   0.523    0.542
        SoC check           0.646  0.695   0.621    0.703
        Twin (proposed)     0.577  0.652   0.559    0.669
        bias EKF (tuned)    0.586  0.605   0.567    0.615
        isolation forest    0.661  0.717   0.623    0.711
```

## Test: clean false alarms
```
dataset            HUST   XJTU
detector                      
EKF (original)    0.062  0.036
EKF (tuned)       0.051  0.018
SoC check         0.021  0.000
Twin (proposed)   0.015  0.000
bias EKF (tuned)  0.005  0.018
isolation forest  0.015  0.107
```

## Test: AUC with the attack from the first sample
```
detector                              EKF (original)  EKF (tuned)  SoC check  Twin (proposed)  bias EKF (tuned)  isolation forest
dataset attack             magnitude                                                                                             
HUST    coordinated_pct    5.0                  0.52         0.74       0.97             0.68              0.62              0.86
                           10.0                 0.59         0.92       1.00             0.97              0.96              0.91
        current_gain_pct   2.0                  0.51         0.50       0.74             0.32              0.33              0.63
                           5.0                  0.55         0.74       0.95             0.70              0.71              0.71
                           10.0                 0.64         0.93       0.99             0.98              0.96              0.79
        current_offset_pct 1.0                  0.50         0.95       0.92             0.88              0.60              0.64
                           2.0                  0.52         0.98       0.98             0.98              0.89              0.72
        voltage_bias_mV    15.0                 0.63         0.57       0.97             0.89              0.89              0.70
                           25.0                 0.78         0.63       0.98             0.97              0.96              0.77
                           50.0                 0.92         0.76       1.00             1.00              0.98              0.82
        voltage_drift_mV   50.0                 0.77         0.58       0.99             0.99              0.94              0.88
        voltage_freeze     1.0                  0.98         1.00       1.00             1.00              1.00              1.00
XJTU    coordinated_pct    5.0                  0.50         0.47       0.66             0.58              0.52              0.83
                           10.0                 0.49         0.48       0.76             0.69              0.60              0.87
        current_gain_pct   2.0                  0.50         0.48       0.60             0.53              0.51              0.55
                           5.0                  0.50         0.48       0.65             0.59              0.52              0.60
                           10.0                 0.50         0.48       0.76             0.70              0.60              0.65
        current_offset_pct 1.0                  0.51         0.56       0.66             0.64              0.54              0.57
                           2.0                  0.53         0.64       0.74             0.76              0.58              0.61
        voltage_bias_mV    15.0                 0.46         0.51       0.60             0.49              0.56              0.69
                           25.0                 0.46         0.52       0.63             0.57              0.60              0.70
                           50.0                 0.45         0.55       0.70             0.74              0.72              0.73
        voltage_drift_mV   50.0                 0.44         0.49       0.60             0.55              0.61              0.80
        voltage_freeze     1.0                  0.47         0.78       0.99             1.00              0.90              1.00
```

## Tier C false alarms
```
           EKF (original)  EKF (tuned)  bias EKF (tuned)  SoC check  isolation forest
dataset                                                                              
RWTH                0.000        0.000             0.000      0.000               0.0
SDU                 0.024        0.062             0.024      0.067               0.0
SNL_LFP             0.000        0.000             0.000      0.000               0.0
UL_Purdue           0.000        0.000             0.000      0.000               0.0
```