# Model M5 (Diagnosis & Root-Cause Attribution): Technical Evaluation Report

## 1. Executive Summary
- Total Evaluation Windows Diagnosed: 500
- Subsystem Origin Accuracy:          95.40%
- Fault Family Classification Accuracy: 95.60%
- Dual-View Consensus Agreement Rate:  86.80% (Target: >95.0%; out-of-fold over all 500 windows)

### Agreement by subsystem origin (%)
```
origin
CAN_BUS_COMM      100.0
NORMAL             96.5
SENSOR_CURRENT     33.3
SENSOR_TEMP       100.0
SENSOR_VOLTAGE     94.0
```

## 2. Key Diagnostic Innovations Implemented
1. **Two-View Consensus Engine**: Enforces that statistical SHAP feature importance and physical M1 parameter drift (R0, Coulomb flux, thermal dissipation) point to the same failure mechanism.
2. **Subsystem Origin Localization**: Discriminates between internal cell aging, voltage sense lead fault, current sensor scaling, thermistor detachment, and CAN bus frame freeze.
3. **Operator-Facing Service Recommendations**: Translates raw numerical telemetry anomalies into direct, actionable maintenance directives for automotive field technicians.
4. **RUL & Trajectory Forecasting**: Distinguishes irreversible degradation from sudden sensor bias.