# Model M4 (Provenance & Explainability): Dual-Lens XAI Evaluation Report

## 1. Executive Summary
- Total Telemetry Windows Analyzed: 500
- Clean Telemetry Windows (Tier C Genuine Aging): 200
- Injected Cyberattack Windows (Tier F Macro):   114
- Stealth Micro-Poisoning Windows (CUSUM Tripped): 186
- Ambiguous Windows Escalated for Review:         0
- Model M4 Provenance Classification Accuracy:     100.00%
- False Positive Rate on Clean Aging:              0.00% (Target: 0.0%)
- True Positive Rate on Adversarial Attacks:       100.00% (Target: 100.0%)

## 2. Key Explainability Findings
1. **Statistical Lens (TreeSHAP & LIME)**: Demonstrates that the primary drivers of attack quarantine are `anomaly_score` (composite physical metric), `soft_weight_m2` (Bayesian confidence), and `cusum_statistic` (Page's sequential test).
2. **Physical Lens (M1 Consistency Oracle)**: Every macro attack breaks at least one first-principles invariant (Ohmic voltage ceiling at 4.01V, Coulomb charge conservation, or Joule dissipation balance), grounding statistical alerts in un-hackable electrochemistry.
3. **Zero False Alarms on Genuine Aging**: Clean cells undergoing severe natural degradation (80% SOH, elevated R0) maintain ||v_oracle|| = 0 and CUSUM = 0.0, guaranteeing that honest battery wear is never mistaken for a cyberattack.
4. **Stealth Micro-Attack Neutralization**: Sub-threshold micro-attacks (+15mV bias, slow drift) that evade single-window detection are exposed by monotonic CUSUM drift accumulation, driving soft Bayesian weights to zero.