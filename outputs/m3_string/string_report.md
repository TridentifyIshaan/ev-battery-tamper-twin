# Cross-cell consistency baseline on a simulated string (Notebook 27)

Strings of 6 real HUST cells of one protocol group (synthetic: the cells were never connected in series), cut to the
prefix of the cycle with identical current. Thresholds at 1 % false alarms on clean validation strings.

Test strings: 7 (groups ['1', '10', '2', '3', '5', '8', '9']); validation groups ['4', '6', '7'].

## Main (consecutive-cycle bundle): clean false alarms at the validation thresholds
```
{"twin": 0.095, "soc_check": 0.009, "neighbour": 0.009, "string_sum": 0.006, "consistency": 0.015, "fused": 0.042, "fused, per-cell only": 0.054, "string_sum@0mV": 0.0, "string_sum@50mV": 0.009}
```

## Main: mean AUC over the three onsets
```
detector                                            twin  soc_check  neighbour  string_sum  consistency  fused  fused, per-cell only
attack                                   magnitude                                                                                  
coordinated_pct, pack frame rewritten    5.0        0.61       0.92       0.64         0.5         0.51   0.93                  0.94
                                         10.0       0.71       0.95       0.74         0.5         0.53   0.97                  0.98
coordinated_pct, pack sensor independent 5.0        0.61       0.91       0.64         1.0         1.00   1.00                  0.94
                                         10.0       0.70       0.94       0.74         1.0         1.00   1.00                  0.97
current_gain_pct                         2.0        0.60       0.62       0.50         0.5         0.50   0.61                  0.63
                                         5.0        0.79       0.75       0.50         0.5         0.50   0.73                  0.78
                                         10.0       0.94       0.86       0.50         0.5         0.50   0.90                  0.93
current_offset_pct                       2.0        0.62       0.65       0.50         0.5         0.50   0.63                  0.65
voltage_bias_mV                          25.0       0.79       0.96       0.86         1.0         1.00   1.00                  0.96
                                         50.0       0.93       0.97       0.93         1.0         1.00   1.00                  0.98
voltage_drift_mV                         50.0       0.78       0.94       0.86         1.0         1.00   1.00                  0.94
voltage_freeze                           1.0        0.93       0.97       0.93         1.0         1.00   0.99                  0.98
```

## Main: detection rate at the 1 % threshold, mean over onsets
```
detector                                            twin  soc_check  neighbour  string_sum  consistency  fused  fused, per-cell only
attack                                   magnitude                                                                                  
coordinated_pct, pack frame rewritten    5.0        0.39       0.55       0.01        0.01         0.01   0.72                  0.73
                                         10.0       0.42       0.77       0.01        0.01         0.01   0.91                  0.91
coordinated_pct, pack sensor independent 5.0        0.39       0.55       0.01        1.00         1.00   1.00                  0.72
                                         10.0       0.42       0.76       0.01        1.00         1.00   1.00                  0.89
current_gain_pct                         2.0        0.33       0.05       0.01        0.01         0.01   0.30                  0.32
                                         5.0        0.45       0.17       0.01        0.01         0.01   0.42                  0.43
                                         10.0       0.77       0.34       0.01        0.01         0.01   0.67                  0.71
current_offset_pct                       2.0        0.42       0.13       0.01        0.01         0.01   0.41                  0.41
voltage_bias_mV                          25.0       0.43       0.77       0.08        1.00         1.00   1.00                  0.84
                                         50.0       0.75       0.83       0.22        1.00         1.00   1.00                  0.92
voltage_drift_mV                         50.0       0.42       0.64       0.08        0.99         0.99   0.99                  0.75
voltage_freeze                           1.0        0.79       0.86       0.48        0.99         0.99   0.98                  0.92
```

## Main: AUC with the attack from the first sample
```
detector                                            twin  soc_check  neighbour  string_sum  consistency  fused  fused, per-cell only
attack                                   magnitude                                                                                  
coordinated_pct, pack frame rewritten    5.0        0.62       0.97       0.68         0.5         0.51   0.97                  0.97
                                         10.0       0.76       0.98       0.79         0.5         0.55   1.00                  1.00
coordinated_pct, pack sensor independent 5.0        0.62       0.97       0.68         1.0         1.00   1.00                  0.97
                                         10.0       0.76       0.98       0.79         1.0         1.00   1.00                  1.00
current_gain_pct                         2.0        0.62       0.71       0.50         0.5         0.50   0.65                  0.68
                                         5.0        0.87       0.88       0.50         0.5         0.50   0.82                  0.87
                                         10.0       0.99       0.97       0.50         0.5         0.50   0.98                  0.99
current_offset_pct                       2.0        0.62       0.73       0.50         0.5         0.50   0.65                  0.68
voltage_bias_mV                          25.0       0.87       0.99       0.90         1.0         1.00   1.00                  0.99
                                         50.0       0.99       1.00       0.96         1.0         1.00   1.00                  1.00
voltage_drift_mV                         50.0       0.87       0.98       0.90         1.0         1.00   1.00                  0.99
voltage_freeze                           1.0        1.00       1.00       1.00         1.0         1.00   1.00                  1.00
```

## Main: string-sum AUC against pack-sensor noise (0, 10, 50 mV)
```
detector                                            string_sum  string_sum@0mV  string_sum@50mV
attack                                   magnitude                                             
coordinated_pct, pack frame rewritten    5.0               0.5             0.5             0.50
                                         10.0              0.5             0.5             0.50
coordinated_pct, pack sensor independent 5.0               1.0             1.0             0.97
                                         10.0              1.0             1.0             0.99
current_gain_pct                         2.0               0.5             0.5             0.50
                                         5.0               0.5             0.5             0.50
                                         10.0              0.5             0.5             0.50
current_offset_pct                       2.0               0.5             0.5             0.50
voltage_bias_mV                          25.0              1.0             1.0             0.93
                                         50.0              1.0             1.0             0.99
voltage_drift_mV                         50.0              1.0             1.0             0.94
voltage_freeze                           1.0               1.0             1.0             0.97
```

## Sensitivity (stored cycles spread over life): mean AUC
```
detector                                            twin  soc_check  neighbour  string_sum  consistency  fused  fused, per-cell only
attack                                   magnitude                                                                                  
coordinated_pct, pack frame rewritten    5.0        0.86       0.76       0.57         0.5         0.56   0.94                  0.94
                                         10.0       0.91       0.84       0.62         0.5         0.61   0.97                  0.97
coordinated_pct, pack sensor independent 5.0        0.85       0.76       0.56         1.0         1.00   1.00                  0.93
                                         10.0       0.92       0.82       0.61         1.0         1.00   1.00                  0.97
current_gain_pct                         2.0        0.83       0.62       0.50         0.5         0.50   0.83                  0.81
                                         5.0        0.98       0.77       0.50         0.5         0.50   0.98                  0.98
                                         10.0       1.00       0.83       0.50         0.5         0.50   1.00                  1.00
current_offset_pct                       2.0        0.88       0.71       0.50         0.5         0.50   0.88                  0.87
voltage_bias_mV                          25.0       0.88       0.91       0.85         1.0         1.00   1.00                  0.89
                                         50.0       0.98       0.95       0.95         1.0         1.00   1.00                  0.98
voltage_drift_mV                         50.0       0.89       0.86       0.86         1.0         1.00   0.99                  0.88
voltage_freeze                           1.0        0.98       0.96       0.96         1.0         1.00   1.00                  0.99
```

Clean false alarms (stored cycles): {"twin": 0.143, "soc_check": 0.0, "neighbour": 0.0, "string_sum": 0.0, "consistency": 0.0, "fused": 0.143, "fused, per-cell only": 0.143, "string_sum@0mV": 0.0, "string_sum@50mV": 0.214}