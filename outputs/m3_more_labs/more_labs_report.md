# Detection on four more laboratories (Notebook 39)

Tier C cells; the attacks are applied to in-memory copies only; seeded cell split, per-dataset thresholds at 1 % false alarms.

## Counts
```
  dataset  val_cells  val_clean_cycles  test_cells  test_clean_cycles  median_fit_error_mV
     RWTH          8               184           7                161                132.2
      SDU          8               176           7                154                 17.9
  SNL_LFP          8               168           7                145                 25.5
UL_Purdue          8               183           7                158                 53.1
```

## Mean AUC over the key settings by onset
```
mode                fixed30  start  random  earlier
dataset   detector                                 
RWTH      arx         0.455  0.538   0.459    0.538
          limits      0.682  0.683   0.682    0.683
          twin        0.584  0.604   0.579    0.610
SDU       arx         0.518  0.514   0.515    0.514
          limits      0.667  0.684   0.630    0.684
          twin        0.645  0.664   0.630    0.676
SNL_LFP   arx         0.499  0.548   0.499    0.548
          limits      0.700  0.703   0.674    0.703
          twin        0.725  0.794   0.704    0.797
UL_Purdue arx         0.539  0.556   0.535    0.556
          limits      0.672  0.682   0.607    0.682
          twin        0.767  0.762   0.695    0.772
```

## Clean false alarms
```
dataset    RWTH    SDU  SNL_LFP  UL_Purdue
detector                                  
arx       0.006  0.019    0.021      0.006
limits    0.000  0.006    0.000      0.013
twin      0.012  0.091    0.007      0.000
```

## AUC with the attack from the first sample
```
detector                                 arx  limits  twin
dataset   attack             magnitude                    
RWTH      coordinated_pct    5.0        0.36    0.59  0.51
                             10.0       0.62    0.70  0.50
          current_gain_pct   2.0        0.41    0.50  0.51
                             5.0        0.33    0.50  0.51
                             10.0       0.67    0.50  0.50
          current_offset_pct 1.0        0.49    0.50  0.48
                             2.0        0.48    0.50  0.47
          voltage_bias_mV    15.0       0.51    0.98  0.60
                             25.0       0.52    0.98  0.72
                             50.0       0.54    0.98  0.78
          voltage_drift_mV   50.0       0.54    0.98  0.70
          voltage_freeze     1.0        1.00    0.50  0.97
SDU       coordinated_pct    5.0        0.48    0.55  0.44
                             10.0       0.47    0.66  0.57
          current_gain_pct   2.0        0.49    0.50  0.42
                             5.0        0.47    0.50  0.44
                             10.0       0.46    0.50  0.57
          current_offset_pct 1.0        0.50    0.50  0.67
                             2.0        0.51    0.50  0.81
          voltage_bias_mV    15.0       0.50    1.00  0.68
                             25.0       0.50    1.00  0.75
                             50.0       0.50    1.00  0.89
          voltage_drift_mV   50.0       0.49    1.00  0.74
          voltage_freeze     1.0        0.81    0.50  1.00
SNL_LFP   coordinated_pct    5.0        0.48    0.94  0.79
                             10.0       0.57    0.99  0.87
          current_gain_pct   2.0        0.50    0.50  0.43
                             5.0        0.49    0.50  0.62
                             10.0       0.49    0.50  0.82
          current_offset_pct 1.0        0.50    0.50  0.70
                             2.0        0.50    0.50  0.81
          voltage_bias_mV    15.0       0.52    0.50  0.84
                             25.0       0.52    0.99  0.87
                             50.0       0.55    1.00  0.92
          voltage_drift_mV   50.0       0.54    1.00  0.87
          voltage_freeze     1.0        0.90    0.50  0.97
UL_Purdue coordinated_pct    5.0        0.49    0.50  0.55
                             10.0       0.62    0.89  0.77
          current_gain_pct   2.0        0.47    0.50  0.45
                             5.0        0.47    0.50  0.57
                             10.0       0.57    0.50  0.78
          current_offset_pct 1.0        0.51    0.50  0.78
                             2.0        0.51    0.50  0.90
          voltage_bias_mV    15.0       0.51    0.86  0.73
                             25.0       0.52    0.98  0.85
                             50.0       0.53    0.98  0.94
          voltage_drift_mV   50.0       0.53    0.98  0.82
          voltage_freeze     1.0        0.96    0.49  1.00
```