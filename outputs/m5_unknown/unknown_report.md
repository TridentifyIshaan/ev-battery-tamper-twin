# Unknown output for the M5 family classifier (Notebook 32)

Alarmed attacked test cycles: 1053. Confidence threshold from cell-grouped CV (rejects 5 % of correctly alarmed known cycles).

## Leave-one-family-out at 5 % rejection, every method
```
                                     n_held  held_rejected held_most_common_wrong_name  known_wrongly_rejected  known_acc_accepted
method           held_out                                                                                                         
confidence       voltage_bias_mV        344          0.006            voltage_drift_mV                   0.061               0.979
mahalanobis      voltage_bias_mV        344          0.718            voltage_drift_mV                   0.041               0.957
isolation_forest voltage_bias_mV        344          0.020            voltage_drift_mV                   0.032               0.955
combined         voltage_bias_mV        344          0.398            voltage_drift_mV                   0.059               0.966
confidence       voltage_drift_mV       116          0.233            current_gain_pct                   0.069               0.987
mahalanobis      voltage_drift_mV       116          0.017            current_gain_pct                   0.039               0.966
isolation_forest voltage_drift_mV       116          0.000            current_gain_pct                   0.029               0.965
combined         voltage_drift_mV       116          0.095            current_gain_pct                   0.045               0.980
confidence       current_gain_pct       228          0.149             coordinated_pct                   0.039               1.000
mahalanobis      current_gain_pct       228          0.171             coordinated_pct                   0.033               0.997
isolation_forest current_gain_pct       228          0.004             coordinated_pct                   0.030               0.998
combined         current_gain_pct       228          0.053             coordinated_pct                   0.034               1.000
confidence       current_offset_pct     129          0.992             voltage_bias_mV                   0.065               0.988
mahalanobis      current_offset_pct     129          0.814            voltage_drift_mV                   0.047               0.968
isolation_forest current_offset_pct     129          0.000            voltage_drift_mV                   0.029               0.967
combined         current_offset_pct     129          0.961            voltage_drift_mV                   0.044               0.976
confidence       voltage_freeze         129          0.000            current_gain_pct                   0.056               0.984
mahalanobis      voltage_freeze         129          1.000                                               0.039               0.962
isolation_forest voltage_freeze         129          1.000                                               0.042               0.962
combined         voltage_freeze         129          1.000                                               0.047               0.975
confidence       coordinated_pct        107          0.019            current_gain_pct                   0.038               1.000
mahalanobis      coordinated_pct        107          0.019            current_gain_pct                   0.035               0.996
isolation_forest coordinated_pct        107          0.000            current_gain_pct                   0.032               0.996
combined         coordinated_pct        107          0.009            current_gain_pct                   0.038               0.999
```

## Mean over left-out families by method and rejection level
```
                               held_rejected_mean  held_rejected_pooled  known_wrongly_rejected_mean  known_acc_accepted_mean  known_acc_forced_mean
method           reject_level                                                                                                                       
combined         0.02                       0.345                 0.314                        0.016                    0.979                  0.974
                 0.05                       0.419                 0.393                        0.044                    0.983                  0.974
                 0.10                       0.494                 0.506                        0.085                    0.988                  0.974
                 0.20                       0.618                 0.662                        0.186                    0.995                  0.974
confidence       0.02                       0.170                 0.127                        0.025                    0.983                  0.974
                 0.05                       0.233                 0.183                        0.055                    0.990                  0.974
                 0.10                       0.300                 0.253                        0.115                    0.996                  0.974
                 0.20                       0.420                 0.364                        0.216                    0.999                  0.974
isolation_forest 0.02                       0.167                 0.123                        0.016                    0.974                  0.974
                 0.05                       0.171                 0.130                        0.032                    0.973                  0.974
                 0.10                       0.231                 0.238                        0.082                    0.973                  0.974
                 0.20                       0.344                 0.356                        0.188                    0.970                  0.974
mahalanobis      0.02                       0.337                 0.334                        0.009                    0.974                  0.974
                 0.05                       0.456                 0.498                        0.039                    0.974                  0.974
                 0.10                       0.576                 0.640                        0.082                    0.974                  0.974
                 0.20                       0.628                 0.695                        0.186                    0.973                  0.974
```