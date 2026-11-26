# Drive-cycle evaluation (Notebook 47): Onori UDDS cells, onset-free, consecutive cycles

Validation cells: ONORI_UDDS/G1, ONORI_UDDS/W4, ONORI_UDDS/W5; test cells: ONORI_UDDS/V4, ONORI_UDDS/V5, ONORI_UDDS/W10, ONORI_UDDS/W3, ONORI_UDDS/W7, ONORI_UDDS/W8, ONORI_UDDS/W9.

## Twin variant (validation cells)
```
            fit_rmse_mV  coordinated_pct  current_gain_pct  current_offset_pct  voltage_bias_mV  voltage_drift_mV  mean_auc
variant                                                                                                                    
adopted           9.932            0.835             0.801               0.917            0.934             0.941     0.885
knots30          14.094            0.826             0.783               0.920            0.927             0.940     0.879
hysteresis       28.225            0.831             0.759               0.897            0.875             0.906     0.854
edge_knots       15.414            0.748             0.705               0.843            0.931             0.939     0.833
```
Chosen: adopted {'hysteresis': False, 'r0_min': 0.0, 'r0_weight': 0.1}

## Mean AUC by attack family (test cells)
```
                                           auc_fused  auc_twin  auc_soc_check  auc_repeat  auc_ekf_default  auc_ekf_best_soc  rate_fused
rule                   attack                                                                                                           
in-domain              coordinated_pct         0.950     0.956          0.972       0.451            0.473             0.894       0.431
                       current_gain_pct        0.931     0.941          0.962       0.500            0.505             0.807       0.301
                       current_offset_pct      0.981     0.979          0.989       0.500            0.569             0.963       0.868
                       replay_v                0.950     0.838          0.859       0.959            0.959             0.973       0.247
                       replay_vi               0.951     0.748          0.786       0.959            0.526             0.680       0.273
                       replay_vi_noise2mV      0.889     0.749          0.791       0.891            0.557             0.689       0.244
                       voltage_bias_mV         0.961     0.977          0.964       0.089            0.859             0.843       0.402
                       voltage_drift_mV        0.959     0.979          0.951       0.072            0.926             0.967       0.359
                       voltage_freeze          0.984     0.981          0.986       0.038            0.950             0.985       0.960
in-domain, holds apart coordinated_pct         0.972     0.978          0.986       0.449            0.471             0.909       0.446
                       current_gain_pct        0.956     0.964          0.979       0.500            0.506             0.819       0.306
                       current_offset_pct      0.993     0.995          0.997       0.500            0.573             0.973       0.892
                       replay_v                0.961     0.856          0.874       0.967            0.977             0.978       0.235
                       replay_vi               0.954     0.759          0.796       0.967            0.522             0.677       0.255
                       replay_vi_noise2mV      0.908     0.759          0.802       0.901            0.554             0.686       0.230
                       voltage_bias_mV         0.991     0.998          0.978       0.081            0.878             0.852       0.491
                       voltage_drift_mV        0.991     0.999          0.965       0.064            0.947             0.977       0.446
                       voltage_freeze          0.993     0.994          0.992       0.027            0.965             0.992       0.972
transfer               coordinated_pct         0.961     0.956          0.972       0.445            0.473             0.894       0.852
                       current_gain_pct        0.947     0.941          0.962       0.500            0.505             0.807       0.733
                       current_offset_pct      0.980     0.979          0.989       0.500            0.569             0.963       0.956
                       replay_v                0.942     0.838          0.859       0.958            0.959             0.973       0.448
                       replay_vi               0.938     0.748          0.786       0.958            0.526             0.680       0.384
                       replay_vi_noise2mV      0.858     0.749          0.791       0.887            0.557             0.689       0.379
                       voltage_bias_mV         0.977     0.977          0.964       0.084            0.859             0.843       0.967
                       voltage_drift_mV        0.979     0.979          0.951       0.075            0.926             0.967       0.967
                       voltage_freeze          0.981     0.981          0.986       0.038            0.950             0.985       0.986
```

## Mean AUC by onset mode
```
                                auc_fused  auc_twin  auc_soc_check  auc_repeat  auc_ekf_default  auc_ekf_best_soc  rate_fused
rule                   mode                                                                                                  
in-domain              earlier      0.976     0.981          0.986       0.303            0.675             0.889       0.680
                       fixed30      0.954     0.967          0.977       0.316            0.673             0.902       0.382
                       random       0.924     0.934          0.931       0.337            0.662             0.859       0.308
                       replay       0.930     0.778          0.812       0.937            0.681             0.780       0.255
                       start        0.974     0.980          0.985       0.304            0.674             0.889       0.638
in-domain, holds apart earlier      0.995     0.999          0.997       0.299            0.683             0.899       0.726
                       fixed30      0.979     0.988          0.992       0.311            0.682             0.914       0.420
                       random       0.950     0.955          0.946       0.333            0.670             0.869       0.327
                       replay       0.941     0.791          0.824       0.945            0.684             0.780       0.240
                       start        0.995     0.999          0.997       0.301            0.682             0.899       0.689
transfer               earlier      0.981     0.981          0.986       0.302            0.675             0.889       0.988
                       fixed30      0.969     0.967          0.977       0.314            0.673             0.902       0.842
                       random       0.941     0.934          0.931       0.332            0.662             0.859       0.740
                       replay       0.913     0.778          0.812       0.935            0.681             0.780       0.404
                       start        0.980     0.980          0.985       0.303            0.674             0.889       0.987
```

## Mean AUC by magnitude
```
                                                     auc_fused  auc_twin  auc_soc_check  auc_repeat  auc_ekf_default  auc_ekf_best_soc  rate_fused
rule                   attack             magnitude                                                                                               
in-domain              coordinated_pct    5.0            0.936     0.946          0.965       0.470            0.479             0.851       0.262
                                          10.0           0.964     0.966          0.979       0.433            0.467             0.938       0.599
                       current_gain_pct   2.0            0.888     0.906          0.940       0.500            0.480             0.599       0.034
                                          5.0            0.941     0.949          0.968       0.500            0.482             0.871       0.266
                                          10.0           0.965     0.967          0.980       0.500            0.555             0.952       0.603
                       current_offset_pct 1.0            0.977     0.976          0.987       0.500            0.543             0.953       0.823
                                          2.0            0.985     0.982          0.991       0.500            0.595             0.973       0.913
                       voltage_bias_mV    15.0           0.945     0.972          0.953       0.149            0.779             0.673       0.140
                                          25.0           0.962     0.976          0.968       0.072            0.860             0.882       0.378
                                          50.0           0.975     0.983          0.971       0.046            0.938             0.975       0.687
                       voltage_drift_mV   50.0           0.959     0.979          0.951       0.072            0.926             0.967       0.359
                       voltage_freeze     1.0            0.984     0.981          0.986       0.038            0.950             0.985       0.960
in-domain, holds apart coordinated_pct    5.0            0.961     0.969          0.981       0.469            0.477             0.865       0.258
                                          10.0           0.983     0.987          0.992       0.429            0.465             0.953       0.634
                       current_gain_pct   2.0            0.918     0.931          0.961       0.500            0.478             0.602       0.021
                                          5.0            0.967     0.972          0.984       0.500            0.481             0.886       0.263
                                          10.0           0.984     0.988          0.992       0.500            0.558             0.968       0.634
                       current_offset_pct 1.0            0.990     0.993          0.996       0.500            0.546             0.962       0.857
                                          2.0            0.996     0.998          0.998       0.500            0.601             0.983       0.928
                       voltage_bias_mV    15.0           0.984     0.995          0.971       0.141            0.794             0.679       0.133
                                          25.0           0.991     0.999          0.982       0.064            0.880             0.893       0.451
                                          50.0           0.996     1.000          0.982       0.037            0.959             0.984       0.888
                       voltage_drift_mV   50.0           0.991     0.999          0.965       0.064            0.947             0.977       0.446
                       voltage_freeze     1.0            0.993     0.994          0.992       0.027            0.965             0.992       0.972
transfer               coordinated_pct    5.0            0.952     0.946          0.965       0.466            0.479             0.851       0.778
                                          10.0           0.969     0.966          0.979       0.423            0.467             0.938       0.926
                       current_gain_pct   2.0            0.914     0.906          0.940       0.500            0.480             0.599       0.479
                                          5.0            0.956     0.949          0.968       0.500            0.482             0.871       0.797
                                          10.0           0.969     0.967          0.980       0.500            0.555             0.952       0.925
                       current_offset_pct 1.0            0.977     0.976          0.987       0.500            0.543             0.953       0.944
                                          2.0            0.983     0.982          0.991       0.500            0.595             0.973       0.967
                       voltage_bias_mV    15.0           0.970     0.972          0.953       0.127            0.779             0.673       0.927
                                          25.0           0.978     0.976          0.968       0.075            0.860             0.882       0.979
                                          50.0           0.983     0.983          0.971       0.051            0.938             0.975       0.997
                       voltage_drift_mV   50.0           0.979     0.979          0.951       0.075            0.926             0.967       0.967
                       voltage_freeze     1.0            0.981     0.981          0.986       0.038            0.950             0.985       0.986
```

## False alarms on clean test cycles
```
                  rule  cycles  cells  fused   twin  soc_check  repeat  ekf_default  ekf_best_soc
             in-domain     292      7 0.0240 0.0137     0.0137  0.0171       0.0000        0.0137
in-domain, holds apart     283      7 0.0106 0.0035     0.0035  0.0106       0.0353        0.0071
              transfer     292      7 0.0342 0.0342     0.0240  0.0068       0.0308        0.0034
```

Clean validation cycles: 144, so a 1 % threshold sits at the sample maximum (in-domain rules are conservative). Multi-day-hold clean test cycles set aside: 9; alarms of the hold-apart fused detector on them: 6.

## Per test cell (in-domain rule)
```
                alarm_fused  alarm_twin  alarm_soc_check  alarm_repeat  alarm_ekf_default  alarm_ekf_best_soc  fit_rmse_mV  auc_fused_attacks
cell                                                                                                                                         
ONORI_UDDS/V4         0.000       0.000            0.000         0.000                0.0               0.000        9.348              0.988
ONORI_UDDS/V5         0.000       0.000            0.000         0.000                0.0               0.000       12.257              0.963
ONORI_UDDS/W10        0.045       0.045            0.023         0.045                0.0               0.000       11.717              0.935
ONORI_UDDS/W3         0.000       0.000            0.000         0.000                0.0               0.000       10.239              0.995
ONORI_UDDS/W7         0.042       0.042            0.042         0.000                0.0               0.062        9.014              0.945
ONORI_UDDS/W8         0.021       0.000            0.021         0.000                0.0               0.021        9.076              0.947
ONORI_UDDS/W9         0.042       0.000            0.000         0.062                0.0               0.000       10.160              0.956
```