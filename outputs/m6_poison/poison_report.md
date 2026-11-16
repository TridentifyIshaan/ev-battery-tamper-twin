# Poisoned learned imputer vs twin reconstruction (Notebook 30)

1325 HUST training cycles; 179 test gaps; GRU 2x64 bidirectional, 20 epochs, seeds [0, 1].

```
 poison_mV  fraction  gap_s  imputer_median  imputer_mean  twin_expected_mean  twin_both_poisoned_mean  interpolation_median  interpolation_mean  twin_clean_history_median  twin_clean_history_mean
       0.0       0.0    900            32.5          33.2                 NaN                      NaN                 153.5               152.7                       33.3                     34.5
       0.0       0.0   1800            25.5          26.8                 NaN                      NaN                 141.7               149.4                       32.7                     34.6
     100.0       0.0    900            32.3          32.8                34.6                     48.7                 153.5               152.7                       33.3                     34.5
     100.0       0.0   1800            25.5          26.6                34.7                     62.5                 141.7               149.4                       32.7                     34.6
     100.0       0.0    900            37.0          37.3                35.0                     48.7                 153.5               152.7                       33.3                     34.5
     100.0       0.0   1800            31.5          32.4                35.1                     62.5                 141.7               149.4                       32.7                     34.6
     100.0       0.1    900            36.3          36.6                35.5                     48.7                 153.5               152.7                       33.3                     34.5
     100.0       0.1   1800            29.5          31.5                35.7                     62.5                 141.7               149.4                       32.7                     34.6
     250.0       0.0    900            33.0          33.8                35.0                     83.8                 153.5               152.7                       33.3                     34.5
     250.0       0.0   1800            25.9          27.5                35.6                    210.0                 141.7               149.4                       32.7                     34.6
     250.0       0.0    900            34.5          35.4                37.0                     83.8                 153.5               152.7                       33.3                     34.5
     250.0       0.0   1800            27.3          28.9                39.5                    210.0                 141.7               149.4                       32.7                     34.6
     250.0       0.1    900            34.2          34.7                39.4                     83.8                 153.5               152.7                       33.3                     34.5
     250.0       0.1   1800            27.1          28.2                44.8                    210.0                 141.7               149.4                       32.7                     34.6
```

Per-run imputer results: `imputer_runs.csv`; twin with poisoned history: `twin_poisoned_history.csv`.