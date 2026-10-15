# Model M4 (Provenance & Explainability): Dual-Lens XAI Evaluation Report

## 1. Executive Summary
- Total Telemetry Windows Analyzed: 500
- Clean Telemetry Windows (Tier C Genuine Aging): 200
- Injected Cyberattack Windows (Tier F Macro):   116
- Stealth Micro-Poisoning Windows (CUSUM Tripped): 131
- Ambiguous Windows Escalated for Review:         53
- Model M4 Provenance Classification Accuracy:     96.67%
- False Positive Rate on Clean Aging (test split): 6.67% (Target: 0.0%)
- True Positive Rate on Attacks (test split):      98.89% (Target: 100.0%)

## 2. Key Explainability Findings
1. **Statistical Lens (TreeSHAP & LIME)**: Demonstrates that the primary drivers of attack quarantine are `anomaly_score` (composite physical metric), `soft_weight_m2` (Bayesian confidence), and `cusum_statistic` (Page's sequential test).
2. **Physical Lens (M1 Consistency Oracle)**: 125 of 150 macro-attack windows break at least one first-principles invariant (Coulomb charge conservation, energy balance, Joule dissipation or monotonicity); the rest are caught by inter-judge discrepancy.
3. **Clean aging**: 0 of 200 clean windows exceed the 0.10 oracle tolerance, and 6 reach the CUSUM alarm threshold.
4. **Stealth micro-attacks**: 131 attack windows are attributed to CUSUM drift accumulation alone; 53 attack windows trip neither the single-window checks nor CUSUM and are escalated as ambiguous.