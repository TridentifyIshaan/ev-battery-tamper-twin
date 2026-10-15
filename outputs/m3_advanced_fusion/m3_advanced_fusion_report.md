# Model M3 (Advanced): Tier 1 Cyber-Physical Fusion Report

## 1. Executive Tournament Summary
- Total Telemetry Windows Evaluated: 500
- Baseline Hard M3 Detection Accuracy: 70.00%
- Advanced Soft M3 Detection Accuracy: 89.80%
- Clean Telemetry False Positive Rate: 3.00% (Target: 0.0%)
- Overall True Positive Rate:          85.00% (Target: 100.0%)
- Macro-Attack TPR:                    100.00%
- Stealth Micro-Attack TPR:            70.00%

Evaluation protocol: 53 interleaved streams of up to 10 windows; the CUSUM detector is reset at the start of every stream. All seeds fixed (SEED=42).

### Per-cohort detection
```
cohort  windows  flagged_%  single_window_%  cusum_only_%
 clean      200        3.0              0.0           3.0
 macro      150      100.0            100.0           0.0
 micro      150       70.0              0.0          70.0
```

### Stealth micro-attack families
```
                  family  windows  streams  TPR_% streams_detected  mean_windows_to_first_alarm
         micro_bias_15mV       50        5   62.0              5/5                          4.6
micro_current_scale_5pct       50        5   90.0              5/5                          2.0
        micro_drift_slow       50        5   58.0              5/5                          4.8
```

## 2. Key Tier 1 Innovations Implemented
1. **Continuous Soft Bayesian Blending**: Replaced discrete binary quarantine switching with smooth C^inf logistic confidence weighting, preventing discrete torque discontinuities in vehicle control.
2. **Multi-Window Temporal CUSUM**: Persistent inter-judge drift monitoring across consecutive windows of one stream (see the micro-attack table above for measured detection rates and delays).
3. **Chemistry-Adaptive Physical Envelopes**: Integrated dual parameter sets for NMC (steep slope, 4.01V ceiling) and LFP (flat plateau, 3.45V ceiling).