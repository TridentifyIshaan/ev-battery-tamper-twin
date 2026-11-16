# Stealth drift tuned to the CUSUM threshold and the CALCE drive-cycle cell (Notebook 40)

Chosen attacker rates (mV per cycle): {"naive": 3.0, "gated": 2.0}

```
strategy  rate_mV_per_cycle  val_runs  val_share_under_threshold  test_runs  test_share_detected  bias_after_5_cycles_mV  bias_after_25_cycles_mV
   naive                0.5        66                      0.985         78                0.038                     2.5                     12.5
   naive                1.0        66                      0.985         78                0.038                     5.0                     25.0
   naive                2.0        66                      0.985         78                0.038                    10.0                     50.0
   naive                3.0        66                      0.970         78                0.051                    15.0                     75.0
   naive                4.0        66                      0.924         78                0.141                    20.0                    100.0
   naive                5.0        66                      0.788         78                0.308                    25.0                    125.0
   naive                6.0        66                      0.758         78                0.423                    30.0                    150.0
   naive                8.0        66                      0.409         78                0.538                    40.0                    200.0
   naive               10.0        66                      0.333         78                0.577                    50.0                    250.0
   naive               15.0        66                      0.015         78                0.910                    75.0                    375.0
   naive                0.0         0                        NaN         78                0.038                     0.0                      0.0
   gated                0.5        66                      0.985         78                0.013                     2.5                     12.5
   gated                1.0        66                      0.970         78                0.013                     5.0                     25.0
   gated                2.0        66                      0.955         78                0.026                    10.0                     50.0
   gated                3.0        66                      0.939         78                0.051                    15.0                     75.0
   gated                4.0        66                      0.894         78                0.167                    20.0                    100.0
   gated                5.0        66                      0.773         78                0.295                    25.0                    125.0
   gated                6.0        66                      0.712         78                0.410                    30.0                    150.0
   gated                8.0        66                      0.394         78                0.538                    40.0                    200.0
   gated               10.0        66                      0.303         78                0.615                    50.0                    250.0
   gated               15.0        66                      0.030         78                0.885                    75.0                    375.0
   gated                0.0         0                        NaN         78                0.000                     0.0                      0.0
```

CALCE dynamic cell mean AUC by onset:
```
          twin    arx  limits
mode                         
earlier  0.541  0.573   0.494
fixed30  0.519  0.567   0.477
random   0.517  0.561   0.488
start    0.540  0.565   0.491
```