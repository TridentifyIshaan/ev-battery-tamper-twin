# Twin near the cut-off voltages (Notebook 22)

Chosen on validation: **8 edge knots (outer 20%) + mask 10%**.

## Validation sweep (mean onset-free twin AUC)
```
                            variant  HUST  XJTU  mean
8 edge knots (outer 20%) + mask 10% 0.912 0.759 0.835
             8 edge knots + mask 5% 0.906 0.758 0.832
             4 edge knots + mask 5% 0.912 0.744 0.828
            4 edge knots + mask 10% 0.905 0.749 0.827
            8 edge knots + mask 10% 0.896 0.755 0.825
            8 edge knots + mask 20% 0.894 0.751 0.822
 8 edge knots (outer 5%) + mask 10% 0.897 0.729 0.813
           12 edge knots + mask 10% 0.872 0.747 0.809
                           mask 20% 0.902 0.677 0.790
                            mask 5% 0.919 0.640 0.779
                           mask 10% 0.905 0.646 0.775
                       4 edge knots 0.820 0.723 0.771
                       current twin 0.851 0.689 0.770
                      40 even knots 0.854 0.683 0.769
                       8 edge knots 0.806 0.718 0.762
```

## Test: mean AUC over key settings
```
mode                  earlier  fixed30  random  start
dataset twin                                         
HUST    chosen twin     0.890    0.985   0.949  0.890
        current twin    0.865    0.935   0.861  0.864
XJTU    chosen twin     0.693    0.633   0.612  0.680
        current twin    0.669    0.577   0.559  0.652
```

## Test: clean false alarms
```
twin     chosen twin  current twin
dataset                           
HUST           0.051         0.015
XJTU           0.054         0.000
```

## Test: AUC at key settings
```
twin                                 chosen twin                      current twin                     
mode                                     earlier fixed30 random start      earlier fixed30 random start
dataset attack             magnitude                                                                   
HUST    coordinated_pct    5.0              0.71    1.00   0.95  0.71         0.68    0.98   0.86  0.68
                           10.0             0.97    1.00   1.00  0.97         0.97    1.00   0.98  0.97
        current_gain_pct   2.0              0.51    0.99   0.86  0.51         0.32    0.79   0.68  0.32
                           5.0              0.65    1.00   0.97  0.65         0.70    0.99   0.86  0.70
                           10.0             0.95    1.00   1.00  0.95         0.98    1.00   0.97  0.98
        current_offset_pct 1.0              0.99    0.96   0.87  0.99         0.88    0.77   0.66  0.88
                           2.0              1.00    1.00   0.96  1.00         0.98    0.93   0.83  0.98
        voltage_bias_mV    15.0             0.91    0.89   0.85  0.91         0.89    0.85   0.76  0.89
                           25.0             0.99    0.99   0.96  0.99         0.97    0.95   0.87  0.97
                           50.0             1.00    1.00   1.00  1.00         1.00    1.00   0.96  1.00
        voltage_drift_mV   50.0             1.00    1.00   0.98  1.00         1.00    0.97   0.90  0.99
        voltage_freeze     1.0              1.00    1.00   1.00  1.00         1.00    1.00   1.00  1.00
XJTU    coordinated_pct    5.0              0.63    0.57   0.55  0.63         0.58    0.47   0.47  0.58
                           10.0             0.72    0.65   0.62  0.72         0.69    0.55   0.53  0.69
        current_gain_pct   2.0              0.57    0.52   0.52  0.57         0.53    0.46   0.48  0.53
                           5.0              0.63    0.58   0.57  0.63         0.59    0.49   0.51  0.59
                           10.0             0.72    0.67   0.65  0.72         0.70    0.58   0.56  0.70
        current_offset_pct 1.0              0.69    0.64   0.63  0.69         0.64    0.59   0.57  0.64
                           2.0              0.77    0.72   0.64  0.77         0.76    0.67   0.60  0.76
        voltage_bias_mV    15.0             0.54    0.51   0.50  0.54         0.49    0.47   0.47  0.49
                           25.0             0.59    0.54   0.52  0.59         0.57    0.51   0.48  0.57
                           50.0             0.73    0.63   0.64  0.73         0.74    0.62   0.61  0.74
        voltage_drift_mV   50.0             0.73    0.56   0.55  0.58         0.74    0.51   0.49  0.55
        voltage_freeze     1.0              0.99    1.00   0.95  0.99         1.00    1.00   0.93  1.00
```

## Median twin fit error (mV)
```
         current twin  chosen twin
dataset                           
HUST             33.2         30.8
XJTU             49.0         48.7
```

## Tier C false alarms
```
           current twin  chosen twin
dataset                             
RWTH              0.000        0.053
SDU               0.024        0.086
SNL_LFP           0.010        0.045
UL_Purdue         0.000        0.000
```