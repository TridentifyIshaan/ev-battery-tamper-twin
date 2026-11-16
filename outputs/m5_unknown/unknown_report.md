# Unknown output for the M5 family classifier (Notebook 32)

Alarmed attacked test cycles: 1053. Confidence threshold from cell-grouped CV (rejects 5 % of correctly alarmed known cycles).

## Leave-one-family-out at 5 % rejection
```
                      tau  n_held  held_rejected  held_misnamed held_most_common_wrong_name  n_known  known_wrongly_rejected  known_acc_accepted  known_acc_forced
held_out                                                                                                                                                          
voltage_bias_mV     0.709     344          0.006          0.994            voltage_drift_mV      709                   0.066               0.982             0.956
voltage_drift_mV    0.766     116          0.233          0.767            current_gain_pct      937                   0.062               0.990             0.970
current_gain_pct    0.965     228          0.202          0.798             coordinated_pct      825                   0.039               1.000             0.996
current_offset_pct  0.726     129          0.969          0.031            voltage_drift_mV      924                   0.068               0.990             0.960
voltage_freeze      0.725     129          0.000          1.000            current_gain_pct      924                   0.073               0.989             0.960
coordinated_pct     0.966     107          0.019          0.981            current_gain_pct      946                   0.037               1.000             0.998
```

## Mean over left-out families by rejection level
```
              held_rejected_mean  held_rejected_pooled  known_wrongly_rejected_mean  known_acc_accepted_mean  known_acc_forced_mean
reject_level                                                                                                                       
0.02                       0.154                 0.118                        0.025                    0.984                  0.973
0.05                       0.238                 0.192                        0.057                    0.992                  0.973
0.10                       0.317                 0.271                        0.114                    0.996                  0.973
0.20                       0.418                 0.361                        0.210                    0.999                  0.973
```