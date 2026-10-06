# Engineering Self-Critique & Remaining Architectural Roadmap

**EV-Battery-Framework: Advanced Cyber-Physical Security & Battery Intelligence**  
*Document Version: 2.0.0 | Date: 6 October 2026*

---

## Executive Summary & Implemented Milestone Overview

This document provides a forward-looking engineering critique and architectural roadmap for the **EV-Battery-Framework**. The goal is to guide the continued transition of the framework from an advanced cyber-physical research prototype into an automotive-grade, production-deployable platform for Battery Management Systems (BMS).

### Verification Status (re-checked 6 October 2026)

| Item | How it was checked | Result |
| :--- | :--- | :--- |
| Test suite | `PYTHONPATH=src pytest tests/` | 123 passed, 108 skipped (all skips need the 44 GB corpus) |
| Notebooks 07–10 | Re-executed end-to-end locally (Python 3.14, torch 2.14, Apple MPS) | All ran without error. Notebook 10 reproduced its saved numbers exactly. Notebook 07 varies run to run because PyTorch is unseeded (accuracy 96.8–98.2%, clean FPR 4.5–8.0% across the saved run and three re-runs). Notebooks 08–09 reproduced their accuracies |
| Notebooks 01–05 | Not re-executed | Need the 44 GB Kaggle corpus, a Kaggle `github_token` secret, and (for 05) a CUDA GPU. Saved outputs only |
| Items 3, 4, 6 below | `tests/test_improvements.py` | Pass |

### Summary of Completed Improvements (Version 1.0 $\to$ 2.0)
The previous Version 1.0 critique identified six urgent reality checks that applied to local execution and theoretical validity. These have now been **implemented in code**. Each item states what was verified and what remains open:

1. **Elimination of the "Inverse Crime" in Model M6 Repair**: In [`notebooks/10_m6_physics_constrained_repair.ipynb`](notebooks/10_m6_physics_constrained_repair.ipynb), the circular evaluation where observer and ground-truth shared identical equations was eliminated. We injected realistic parametric mismatch ($R_{0, true} = 1.15 \times R_{0, model}$, $C_{1, true} = 0.80 \times C_{1, model}$) and $15\,\text{mV}$ unmodeled hysteresis noise. The nominal observer now reports **16.80 mV RMSE** against 54.29 mV for naive interpolation (a 69.1% reduction). The +350 mV bias is suppressed to a 16.8 mV residual error. The previous run reported 0.68 mV (98.6%), which only reflected the shared equations; the higher number is the honest one.
2. **Recursive 2RC State Observer for Current Reconstruction**: In [`src/battery_loader/repair_m6.py`](src/battery_loader/repair_m6.py), static Ohm's law inversion was upgraded to a dynamic recursive state observer tracking polarization overpotentials $\hat{V}_{RC1}[k]$ and $\hat{V}_{RC2}[k]$. Reconstructed current RMSE dropped from 1.063 A to **0.141 A** when generator and observer share parameters (the `tests/test_improvements.py` scenario), which meets the $<0.30\,\text{A}$ roadmap target. Under the realistic Notebook 10 scenario (parameter mismatch + 15 mV noise) it dropped from 1.360 A to **0.636 A** (naive interpolation: 2.452 A), so the target is **not yet met** under realistic conditions.
3. **Current-Variance-Adaptive CUSUM Slack**: In [`src/battery_loader/fusion_m3.py`](src/battery_loader/fusion_m3.py), dynamic slack $K[k] = K_0 + \alpha \cdot \sigma_I[k]$ was implemented in `CUSUMDetector` to accommodate aggressive acceleration/regen current transients without triggering false alarms.
4. **Operational State Machine Gating**: In [`src/battery_loader/fusion_m3.py`](src/battery_loader/fusion_m3.py), `handle_state_transition()` was added to gate drift accumulators across `Drive`, `Charge`, and `Park` operating regimes.
5. **Sample Size Expansion ($N=500$ Evaluation Windows)**: Across [`notebooks/07_m3_advanced_fusion.ipynb`](notebooks/07_m3_advanced_fusion.ipynb), [`notebooks/08_level_E_explainable_AI.ipynb`](notebooks/08_level_E_explainable_AI.ipynb), and [`notebooks/09_m5_root_cause_diagnosis.ipynb`](notebooks/09_m5_root_cause_diagnosis.ipynb), evaluation datasets were scaled five-fold to 500 windows (200 Clean, 150 Macro, 150 Micro, plus 50 LFP), ensuring $N \ge 25$ samples per class and warning-free 5-Fold Stratified Cross-Validation. The larger sample changed the headline numbers. Advanced M3 accuracy went from 100% to 97.2% with a 7.0% clean false-positive rate (it had been 0%). M5 cross-validated accuracy went from 69.0% (family) / 78.0% (origin) to 100% / 100%. All windows in Notebooks 07–09 are synthetic.
   * *Caveat found during re-verification:* the CUSUM detector is never reset between cohorts, and attack windows are streamed after all clean ones. None of the 150 micro-attack windows crossed the single-window threshold; they are all flagged only because the statistic carried over from the macro-attack cohort (it stayed above ~1,900 against a threshold of 4.5). Resetting the detector per stream or interleaving cohorts is needed before the micro-attack result can be claimed.
6. **Elimination of Magic Constants via Adaptive Statistical Envelopes**: In [`src/battery_loader/diagnosis_m5.py`](src/battery_loader/diagnosis_m5.py), hardcoded constants (`0.05`, `4.5`, `0.01`) were replaced with dynamically calibrated $(\mu + 3\sigma)$ baseline envelopes via `get_adaptive_threshold()`.

The remaining sections below detail the **open physical, multi-cell, and embedded hardware architectures** prioritized for future production integration.

---

## Table of Contents
- [1. Open Architectural Challenges](#1-open-architectural-challenges)
  - [1.1 Pack-Level Multicell Constraints vs. Single-Cell Abstraction](#11-pack-level-multicell-constraints-vs-single-cell-abstraction)
  - [1.2 The LFP Chemistry Observability Challenge (The Flat Plateau)](#12-the-lfp-chemistry-observability-challenge-the-flat-plateau)
  - [1.3 Real-World 3-Tier Embedded & Cloud Deployment Model](#13-real-world-3-tier-embedded--cloud-deployment-model)
- [2. Prioritized Implementation Roadmap](#2-prioritized-implementation-roadmap)

---

## 1. Open Architectural Challenges

### 1.1 Pack-Level Multicell Constraints vs. Single-Cell Abstraction

#### The Architectural Gap
Currently, the telemetry pipeline models battery dynamics primarily at the individual cell abstraction: $(V, I, T, \Delta t)$.

In production electric vehicles (400V or 800V architectures):
- **Cell Series Topology**: 96 to 192 cell groups are connected in series (e.g., 96s2p, 108s1p).
- **Voltage Measurement**: Individual cell voltages are measured via multichannel Battery Monitoring ICs (BMICs; e.g., Analog Devices ADBMS6815, Texas Instruments BQ79616).
- **Current Measurement**: The entire series string shares **a single master current shunt or fluxgate Hall sensor**.
- **Temperature Distribution**: NTC thermistors are populated sparsely (typically 1 sensor per 4 to 8 cells).

#### The Multi-Cell Physical Invariant
This physical arrangement yields a strong pack-level constraint:
$$\sum_{i=1}^{N_{cells}} V_{cell, i}[k] = V_{pack\_link}[k]$$

```
                   PACK SERIES STRING VOLTAGE CONSTRAINT
 ┌──────┐     ┌──────┐     ┌──────┐           ┌──────┐
 │Cell 1│ ─── │Cell 2│ ─── │Cell 3│ ── ··· ── │Cell N│
 └──┬───┘     └──┬───┘     └──┬───┘           └──┬───┘
    │ V_1        │ V_2        │ V_3              │ V_N
    └────────────┴────────────┴──────────────────┴───────► Σ V_i = V_pack (Link)
```

#### Engineering Benefit for Future Implementation
1. **Single-Cell Sensor Attack Isolation**: If an attacker tampers with an individual cell voltage channel (+150 mV offset), $V_{pack}$ measured at the inverter DC link will diverge from $\sum V_{cell, i}$. Simple outlier voting ($\Delta V_i = V_{cell, i} - \text{median}(\mathbf{V})$) pinpoints the corrupted channel with mathematical certainty.
2. **Current Sensor Fault Isolation**: If the master current sensor is attacked or drifts, *every cell in the series string* will simultaneously exhibit an identical Coulomb integration discrepancy. This immediately isolates the fault origin to `CURRENT_SENSOR_HALL` without ambiguity.

---

### 1.2 The LFP Chemistry Observability Challenge (The Flat Plateau)

#### The Electrochemical Reality
In Lithium Iron Phosphate ($\text{LiFePO}_4$ / LFP) cells:
- Between 20% and 80% SOC, the Open Circuit Voltage (OCV) curve is exceptionally flat:
  $$3.28\,\text{V} \le OCV_{LFP} \le 3.32\,\text{V} \implies \frac{dOCV}{dSOC} \approx 0$$
- In this two-phase plateau region, terminal voltage provides virtually zero mathematical observability into State of Charge.

```
           NMC vs. LFP OPEN-CIRCUIT VOLTAGE OBSERVABILITY
 Voltage (V)
   4.2 ┌─────────────────────────/ (NMC: Monotonic, High Observability)
   3.8 │                     /
   3.4 │   ┌──────────────────────┐  (LFP: Flat Plateau, Low Observability)
   3.0 │  /
       └─────────────────────────────►
       0%         25%         75%    100%  SOC
```

#### Vulnerability Under Cyberattack
If an adversary injects a stealth current drift or subtle scale factor during cruising in an LFP-powered vehicle:
1. Coulomb counting will slowly drift away from true SOC.
2. Terminal voltage cannot correct the drift because true equilibrium OCV remains unchanged across a 40% SOC interval.
3. Model M1 cannot detect divergence until the cell exits the plateau at $<15\%$ or $>85\%$ SOC, risking premature discharge cut-off.

#### Recommended Future Implementation
For LFP chemistries:
1. De-weight static OCV tracking within $20\% \le SOC \le 80\%$.
2. Implement **Dynamic Pulse Impedance Tracking**:
   $$R_{int} = \left|\frac{\Delta V_{pulse}}{\Delta I_{pulse}}\right|$$
   During acceleration and regenerative braking current steps ($\Delta I > 20\,\text{A}$), dynamic apparent impedance remains observable even when $OCV$ is invariant.
3. Couple thermal dissipation tracking ($I^2 R_0$ vs $h A (T - T_{amb})$) to verify current magnitude independently of voltage.

---

### 1.3 Real-World 3-Tier Embedded & Cloud Deployment Model

#### The Compute Reality Check
The current reference framework is implemented in Python utilizing high-level scientific and deep learning dependencies (`torch`, `scikit-learn`, `scipy`, `pandas`).

In commercial automotive production, Battery Management System Electronic Control Units (ECUs):
- Run on safety microcontrollers (e.g., **Infineon AURIX TC397**, **NXP S32K3**, **ST Stellar**).
- Hardware constraints: 200–300 MHz clock, 4–16 MB Flash, 1–4 MB SRAM.
- Software constraints: Real-time deterministic C/C++, MISRA-C compliance, ISO 26262 ASIL-D functional safety, 10–50 ms cyclic task execution.
- High-level Python runtimes and unconstrained dynamic autograd tape recording cannot execute directly on microcontrollers.

#### Target 3-Tier Operational Architecture
Future deployment should follow a clear 3-tier partitioning:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                    3-TIER OPERATIONAL DEPLOYMENT MODEL                       │
├──────────────────────────────────────────────────────────────────────────────┤
│ TIER 1: ON-CHIP BMS ECU (Real-Time Embedded | MISRA-C | 10–50 ms loop)       │
│ • Model M1 2RC Thévenin Observer (Fixed-point recursive state space)         │
│ • Real-time Ohm's Law & Coulomb Monotonicity Checks                          │
│ • Temporal CUSUM Sub-Threshold Residual Detector                             │
│ • Triggers safe contactor open / limp-home mode on physical violation        │
├──────────────────────────────────────────────────────────────────────────────┤
│ TIER 2: VEHICLE EDGE GATEWAY / TELEMATICS UNIT (Linux / QNX | 1–5 sec loop)  │
│ • Model M2 Sequence Model (INT8 Quantized ONNX / TensorRT runtime)           │
│ • Model M3 Soft Bayesian Blending & Anomaly Score Synthesis                  │
│ • Model M6 Physics-Constrained State Reconstruction (Observer Repair)        │
│ • Feeds healed telemetry to vehicle instrument cluster & torque controller   │
├──────────────────────────────────────────────────────────────────────────────┤
│ TIER 3: FORENSIC CLOUD & SERVICE BAY (On-Demand / Workshop Diagnostic Tool) │
│ • Model M4 Dual-Lens Explainable AI (Full TreeSHAP + Local LIME)             │
│ • Model M5 Multi-Class Root-Cause Diagnostic Classifier                      │
│ • Fleet-wide adversarial provenance auditing & warranty fraud forensics      │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Prioritized Implementation Roadmap

The following table summarizes the remaining architectural objectives for subsequent development phases:

| Priority | Focus Area | Description | Target Deliverable |
| :---: | :--- | :--- | :--- |
| **P0** | **Evaluation hygiene** | Seed PyTorch in Notebook 07; reset `CUSUMDetector` per stream (or interleave cohorts) so micro-attack detection is tested fairly; compute the M5 two-view agreement rate instead of hard-coding it. | Reproducible M3/M4/M5 numbers and a valid stealth-attack result. |
| **P1** | **Multicell Pack Invariants** | Incorporate pack series string constraint $\sum V_{cell, i} = V_{pack}$ into physical oracle checks. | Multi-cell voltage consensus and string-level current sensor attack isolation. |
| **P1** | **LFP Plateau Observability** | Implement dynamic pulse impedance $R_{int} = \|\Delta V / \Delta I\|$ during high C-rate transients. | Accurate state tracking and attack detection across 20%–80% SOC flat plateau. |
| **P2** | **Embedded C Code Generation** | Translate Model M1 2RC observer and CUSUM detector into MISRA-C compliant C routines. | Target firmware footprint $<250\,\text{KB}$ Flash, $<64\,\text{KB}$ RAM for AURIX TC397. |
| **P2** | **INT8 Model Quantization** | Export Model M2 (TCN and Mamba SSM) to ONNX INT8 representation for edge gateway deployment. | Edge inference latency $<15\,\text{ms}$ on ARM Cortex-A53 / automotive gateway. |

---

## 3. Conclusion

With the empirical reality checks (Inverse Crime, recursive current inversion, adaptive CUSUM slack, sample size scaling, and baseline statistical envelopes) now implemented in the codebase, the framework has a much more defensible foundation. The open evaluation issues listed under P0 should be closed before the stealth-attack and current-repair results are presented as final. The remaining roadmap items provide a clear path forward toward multi-cell pack validation and automotive embedded integration.
