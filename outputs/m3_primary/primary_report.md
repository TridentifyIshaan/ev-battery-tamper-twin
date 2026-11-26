# Primary evaluation (Notebook 46): onset-free, consecutive cycles, fused open-loop detector

## Mean AUC by attack family (mean over magnitudes and onset modes)
```
                                  auc_fused  auc_twin  auc_soc_check  auc_repeat  auc_ekf_default  auc_ekf_best_soc  rate_fused
group         attack                                                                                                           
CALCE_DYNAMIC coordinated_pct         0.565     0.531          0.542       0.466            0.551             0.545       0.306
              current_gain_pct        0.561     0.533          0.512       0.500            0.549             0.546       0.306
              current_offset_pct      0.475     0.487          0.509       0.500            0.477             0.489       0.306
              replay_v                0.744     0.523          0.499       1.000            0.499             0.482       0.713
              replay_vi               0.715     0.391          0.403       1.000            0.341             0.346       0.697
              replay_vi_noise2mV      0.696     0.391          0.403       1.000            0.344             0.347       0.212
              voltage_bias_mV         0.534     0.536          0.343       0.643            0.508             0.519       0.310
              voltage_drift_mV        0.520     0.525          0.372       0.583            0.505             0.513       0.306
              voltage_freeze          0.530     0.544          0.446       0.459            0.504             0.494       0.306
HUST          coordinated_pct         0.995     0.998          0.890       0.006            0.597             0.981       0.975
              current_gain_pct        0.986     0.992          0.856       0.500            0.606             0.936       0.869
              current_offset_pct      0.979     0.983          0.877       0.500            0.526             0.952       0.927
              replay_v                0.961     0.749          0.730       0.909            0.764             0.764       0.659
              replay_vi               0.969     0.763          0.735       0.909            0.610             0.650       0.737
              replay_vi_noise2mV      0.738     0.762          0.753       0.078            0.610             0.650       0.453
              voltage_bias_mV         0.977     0.979          0.933       0.000            0.782             0.578       0.853
              voltage_drift_mV        0.992     0.995          0.937       0.000            0.816             0.614       0.952
              voltage_freeze          1.000     1.000          0.986       0.000            0.975             1.000       1.000
NASA_RANDOM   coordinated_pct         0.524     0.542          0.570       0.438            0.553             0.576       0.091
              current_gain_pct        0.552     0.547          0.560       0.500            0.563             0.583       0.096
              current_offset_pct      0.525     0.526          0.559       0.500            0.531             0.544       0.085
              replay_v                0.971     0.544          0.533       1.000            0.517             0.542       0.997
              replay_vi               0.972     0.484          0.497       1.000            0.508             0.518       0.997
              replay_vi_noise2mV      0.897     0.484          0.497       0.994            0.508             0.518       0.202
              voltage_bias_mV         0.477     0.468          0.510       0.500            0.479             0.482       0.088
              voltage_drift_mV        0.459     0.467          0.526       0.477            0.472             0.490       0.088
              voltage_freeze          0.478     0.461          0.531       0.513            0.467             0.483       0.093
XJTU          coordinated_pct         0.644     0.575          0.654       0.299            0.499             0.508       0.139
              current_gain_pct        0.625     0.562          0.630       0.500            0.506             0.508       0.109
              current_offset_pct      0.653     0.607          0.671       0.500            0.500             0.582       0.174
              replay_v                0.974     0.670          0.639       0.999            0.592             0.704       0.975
              replay_vi               0.978     0.735          0.724       0.999            0.455             0.615       0.973
              replay_vi_noise2mV      0.763     0.734          0.724       0.720            0.455             0.615       0.432
              voltage_bias_mV         0.651     0.562          0.588       0.139            0.498             0.517       0.096
              voltage_drift_mV        0.659     0.574          0.585       0.132            0.495             0.510       0.100
              voltage_freeze          0.981     0.980          0.876       0.002            0.464             0.855       0.940
XJTU-RW       coordinated_pct         0.622     0.636          0.595       0.462            0.491             0.550       0.006
              current_gain_pct        0.592     0.604          0.569       0.500            0.498             0.522       0.006
              current_offset_pct      0.707     0.735          0.591       0.500            0.495             0.692       0.025
              replay_v                1.000     0.809          0.665       1.000            0.770             0.881       0.999
              replay_vi               1.000     0.705          0.689       1.000            0.514             0.639       0.999
              replay_vi_noise2mV      0.992     0.705          0.688       1.000            0.514             0.639       0.255
              voltage_bias_mV         0.606     0.615          0.540       0.245            0.509             0.530       0.026
              voltage_drift_mV        0.616     0.627          0.547       0.265            0.515             0.507       0.029
              voltage_freeze          0.982     0.984          0.968       0.013            0.776             0.950       0.924
```

## Mean AUC by onset mode
```
                       auc_fused  auc_twin  auc_soc_check  auc_repeat  auc_ekf_default  auc_ekf_best_soc  rate_fused
group         mode                                                                                                  
CALCE_DYNAMIC earlier      0.539     0.538          0.445       0.539            0.533             0.538       0.308
              fixed30      0.533     0.514          0.461       0.536            0.505             0.503       0.306
              random       0.527     0.515          0.475       0.517            0.509             0.511       0.306
              replay       0.718     0.435          0.435       1.000            0.395             0.392       0.541
              start        0.539     0.536          0.447       0.542            0.532             0.537       0.308
HUST          earlier      0.996     0.997          0.941       0.208            0.712             0.850       0.951
              fixed30      0.991     0.993          0.884       0.209            0.675             0.838       0.932
              random       0.960     0.970          0.844       0.212            0.641             0.818       0.807
              replay       0.889     0.758          0.739       0.632            0.661             0.688       0.616
              start        0.996     0.997          0.939       0.208            0.705             0.835       0.951
NASA_RANDOM   earlier      0.527     0.506          0.545       0.516            0.520             0.531       0.095
              fixed30      0.497     0.512          0.545       0.463            0.519             0.535       0.087
              random       0.496     0.510          0.541       0.465            0.518             0.536       0.086
              replay       0.947     0.504          0.509       0.998            0.511             0.526       0.732
              start        0.521     0.509          0.544       0.511            0.520             0.533       0.094
XJTU          earlier      0.708     0.643          0.683       0.283            0.504             0.557       0.240
              fixed30      0.653     0.580          0.623       0.314            0.492             0.555       0.156
              random       0.625     0.572          0.603       0.328            0.490             0.542       0.135
              replay       0.905     0.713          0.696       0.906            0.501             0.645       0.793
              start        0.702     0.636          0.678       0.291            0.504             0.552       0.231
XJTU-RW       earlier      0.709     0.725          0.630       0.336            0.522             0.605       0.105
              fixed30      0.620     0.632          0.582       0.385            0.530             0.591       0.091
              random       0.598     0.607          0.567       0.410            0.522             0.573       0.073
              replay       0.997     0.740          0.681       1.000            0.599             0.720       0.751
              start        0.691     0.706          0.625       0.349            0.520             0.597       0.100
```

## Negative control: clean false-alarm rate of every detector at its 1 % validation threshold
```
                  cells         group  cycles  n_cells                                reference  fused   twin  soc_check  repeat  ekf_default  ekf_best_soc
           test (clean)          HUST     624       13 HUST/XJTU validation of the same dataset 0.0080 0.0112     0.0128  0.0208       0.0176        0.0160
           test (clean)          XJTU     182        4 HUST/XJTU validation of the same dataset 0.0604 0.0220     0.0495  0.0000       0.0055        0.0110
Tier C (genuine ageing)          RWTH     720       15              pooled HUST+XJTU validation 0.0000 0.0000     0.0000  0.0000       0.0000        0.0000
Tier C (genuine ageing)           SDU     682       15              pooled HUST+XJTU validation 0.1540 0.0938     0.1246  0.0220       0.0806        0.0235
Tier C (genuine ageing)       SNL_LFP     688       15              pooled HUST+XJTU validation 0.0334 0.0247     0.0015  0.0145       0.0000        0.0000
Tier C (genuine ageing)     UL_Purdue     716       15              pooled HUST+XJTU validation 0.0140 0.0000     0.0000  0.0223       0.0000        0.0000
          field (clean) CALCE_DYNAMIC      36        1              pooled HUST+XJTU validation 0.3056 0.0556     0.2778  0.0000       0.0278        0.0556
          field (clean)   NASA_RANDOM    1229       28              pooled HUST+XJTU validation 0.0846 0.0862     0.0008  0.0024       0.0919        0.0854
          field (clean)       XJTU-RW     376        8              pooled HUST+XJTU validation 0.0080 0.0080     0.0000  0.0000       0.0000        0.0000
```