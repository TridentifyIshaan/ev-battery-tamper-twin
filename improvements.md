# Engineering Self-Critique & Remaining Architectural Roadmap

**EV-Battery-Framework: Advanced Cyber-Physical Security & Battery Intelligence**  
*Document Version: 4.0.0 | Date: 17 October 2026*

---

## Executive Summary & Implemented Milestone Overview

This document provides a forward-looking engineering critique and architectural roadmap for the **EV-Battery-Framework**. The goal is to guide the continued transition of the framework from an advanced cyber-physical research prototype into an automotive-grade, production-deployable platform for Battery Management Systems (BMS).

### Verification Status (re-checked 17 October 2026)

| Item | How it was checked | Result |
| :--- | :--- | :--- |
| Test suite | `PYTHONPATH=src pytest tests/` | 164 passed, 108 skipped (all skips need the 44 GB corpus) |
| Notebook 12 (real-data export) | Kaggle, Version 2 | 353 of 354 cells exported in 17 min; split identical to Notebook 05 |
| Notebooks 13–16 (real-data pipeline) | Executed locally on the exported bundle | Model and threshold choices on train/validation cells; test cells scored once |
| Notebook 05 | Kaggle (GPU T4 x2), Version 6 | Window-based M2, superseded by Notebook 13 |
| Notebooks 07–11 | Executed locally | Synthetic study, superseded by Notebooks 13–16 (kept as development history) |
| Notebooks 01–04 | Saved outputs | Every code cell parses |

### Version 3.0 → 4.0: Redesign on Real Data (16–17 October 2026)

The synthetic study (Notebooks 07–11) did not transfer to real cells: run on real windows with the trained M2, M3 detected 53 % of obvious and 14 % of stealth attacks at 7 % false alarms, M1's SOH error was 14.9 %, and M6 repair lost to straight-line interpolation on every channel. The framework was therefore rebuilt on real data (README Section 0):

| Component | Before (real-data check of the old design) | After (held-out test cells) |
| :--- | :--- | :--- |
| M2 SOH | 512-sample windows, R² 0.09–0.17 | Partial voltage-aligned curves: RMSE 0.71–1.44 %, R² 0.97–0.98 (Stanford, HUST, XJTU); all test cells 1.60 %, R² 0.958; about half the error of an ICA baseline and better than a 1D CNN |
| M1 | One generic ECM per chemistry; oracle flagged 75–100 % of clean windows | Per-cell twin learned from the cell's own cycles; open-loop voltage prediction from current |
| M3 | SOH-discrepancy CUSUM | Robust twin-residual test. HUST: AUC 0.84 (15 mV bias), 0.97 (5 % current gain), 0.96 (5 % coordinated) vs 0.52–0.57 for an EKF χ² detector; over 5 cycles 76–86 % of 25 mV / 5 % attacks caught at ~1 % false alarms; Tier C false alarms 0–1.4 % |
| M4/M5 | Random window splits (cell leakage) | Cell-grouped CV; M4 test AUC 0.92 at 2.3 % false alarms; M5 97 % on alarms; two-view agreement 92.9 % with learned physical rules |
| M6 | Lost to interpolation | ≈5× better than interpolation on 15–30 min gaps |

Data fixes made along the way: Stanford cells were silently dropped (missing optional column); per-cell SOH labels used an unset 2.0 Ah nominal; Stanford discharge curves are stored sorted by voltage; XJTU's per-step clock resets; Farasis charge pulses split cycles; class imbalance in M4/M5.

### Version 2.0 → 3.0: Roadmap P0–P2 Implemented (15 October 2026)

**P0, evaluation hygiene (done).**
* Notebook 07 seeds `random`, NumPy and PyTorch and sets deterministic algorithms.
* The 500 windows are grouped into 53 streams of up to 10 consecutive windows from one cohort and family. Streams are shuffled (clean and attacked drives interleave), and `M3HybridFusion.evaluate_arbitration_batch(..., stream_ids=...)` resets CUSUM at every stream boundary.
* Every FPR / TPR / agreement figure in Notebooks 07–09 is now computed. Several were hard-coded strings: LFP FPR "0.00 %", M4 FPR / TPR "0.00 % / 100 %", M5 agreement "98 %" and the per-family agreement bar chart.
* M5 two-view agreement is computed out-of-fold over all 500 windows, using the exact raw windows M3 evaluated (exported by Notebook 07). CAN-bus diagnoses no longer agree unconditionally.

The corrected results replace the earlier ones:

| Metric | Before P0 | After P0 |
| :--- | :---: | :---: |
| M3 advanced accuracy | 97.2 % (unseeded, 96.8–98.2 %) | **89.8 %** (reproducible) |
| Clean FPR | 7.0 % | **3.0 %** (all six from CUSUM) |
| Stealth micro-attack TPR | 100 % (stream-order artefact) | **70 %**; 15 / 15 streams detected after a mean of 2.0–4.8 windows |
| M4 test accuracy / FPR / TPR | 100 % / 0 % / 100 % | **96.7 % / 6.7 % / 98.9 %** |
| M5 CV accuracy (family / origin) | 100 % / 100 % | **95.6 % / 95.4 %** |
| Two-view agreement | 98 % (hard-coded) | **86.8 %** (current-sensor faults 33 %) |
| LFP FPR, full M3 fusion | 0.00 % (hard-coded) | **98 %**. The oracle passes every window; M2 (NMC-only) disagrees with the LFP anchor by 13 % SOH |

**P1, multicell pack invariants (done).** `src/battery_loader/pack_m1.py` adds `simulate_pack` (series string of 2RC cells with SOC / R0 / capacity spread), `calibrate_pulse_impedance` and `evaluate_pack_consistency`:
* *String sum*: residual $V_{pack} - \sum V_{cell,i} - I R_{bus}$. Outlier cells whose offsets cancel the residual are named as tampered channels. A residual that no cell explains points to the pack-voltage sensor. An outlier with an intact sum is a genuinely weak cell, not an attack.
* *Shared current*: per-cell pulse impedance against a calibrated reference. A common-mode shift with low cross-cell spread isolates a current-sensor gain error.

Notebook 11 results (96s pack, 40 Monte-Carlo trials per scenario, synthetic):

| Scenario | Detected | Correctly isolated |
| :--- | :---: | :---: |
| Clean pack (false alarms) | 0 % | – |
| One cell channel +150 mV / −80 mV | 100 % / 100 % | 100 % / 100 % |
| Two cell channels +100 mV | 100 % | 100 % |
| Pack voltage sensor +0.4 V | 100 % | 100 % |
| Current gain ×1.25 / ×0.80 | 100 % / 100 % | 100 % / 100 % |
| Genuine weak cell −120 mV (not an attack) | – | 100 % classed `CELL_IMBALANCE` |
| One cell channel +30 mV | 2.5 % | 0 % |
| Current gain ×1.10 | 0 % | 0 % |

The last two are inside the default tolerances on purpose. The 50 mV string-sum tolerance has to cover the pack-voltage sensor's absolute error. The 0.87–1.15 impedance band has to absorb the common-mode resistance change with pack temperature.

**P1, LFP plateau observability (done).**
* The LFP OCV polynomial was not physical: it decreased with SOC above 50 % and spanned only 3.19–3.225 V. It is replaced by the monotonic analytic curve `lfp_ocv` (2.70 V empty, plateau 3.26–3.33 V between 18 % and 87 % SOC, 3.58 V full).
* `ECMParams.plateau_soc_range()` finds the plateau. `evaluate_m1_consistency(plateau_aware=True)` (the default) skips the OCV charge-balance check there and instead requires pulse impedance $\ge 0.85\,R_0$ (aging cannot lower resistance) and a reported-Joule-heat / thermistor-heat ratio inside 0.4–2.5. NMC behaviour is bit-for-bit unchanged.

| LFP case (100 windows each) | Legacy check | Plateau-aware |
| :--- | :---: | :---: |
| Clean (false alarms) | 100 % | **0 %** |
| Current ×0.5 / ×0.3 (under-reporting) | 0 % / 0 % | **100 % / 100 %** |
| Current ×2.5, voltage +250 mV, thermal spoof | 100 % | 100 % |
| Current ×1.25 | 100 %* | 10 % |
| Voltage +15 mV | 100 %* | 0 % |

\* The legacy check flags every LFP window, so its detections carry no information.

**P2, INT8 quantization (done).** `src/battery_loader/export_m2.py` and `tools/export_m2_int8.py` export the TCN and Mamba SSM (Notebook 05 configurations) to ONNX FP32 and to INT8 (ONNX Runtime static QDQ, per-channel weights, calibrated on clean windows). Two Mamba export bugs were fixed along the way. `Tensor.unfold` in the CPU fast path has no ONNX symbolic, and the in-place `SelectiveScanFn` kernel traced to a wrong graph (errors of hundreds of % SOH). Export now goes through an out-of-place reference scan and matches PyTorch exactly.

Results on the **trained** models and **real** held-out test windows (Notebook 05 final cell, Kaggle CPU, 1 thread, batch 1; calibrated on 40 validation windows; 430 test windows):

| Model | FP32 → INT8 size | ONNX vs PyTorch | INT8 vs FP32 MAE / max (% SOH) | MAE vs truth FP32 → INT8 | p50 latency FP32 → INT8 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TCN | 1.01 → **0.35 MB** | 0.0001 | **0.28 / 3.52** | 6.91 → 6.98 % | 4.32 → 5.15 ms |
| Mamba SSM | 4.24 → 4.78 MB | 0.0000 | 0.79 / 4.54 | 6.96 → 7.12 % | 58.5 → 89.8 ms |

**The TCN quantizes acceptably:** a third of the size for +0.07 points of MAE. It is not faster on Kaggle's CPU (it was about 2× faster on Apple silicon), so the speed gain depends on the CPU's INT8 support. **The Mamba SSM does not benefit:** its scan unrolls into 512 steps × 3 layers of small element-wise ops that stay in FP32, and the added Q/DQ nodes make it larger and slower. A fast Mamba export would need a native selective-scan kernel or a chunked / parallel-scan reformulation.

### Summary of Completed Improvements (Version 1.0 $\to$ 2.0)
The previous Version 1.0 critique identified six urgent reality checks that applied to local execution and theoretical validity. These have now been **implemented in code**. Each item states what was verified and what remains open:

1. **Elimination of the "Inverse Crime" in Model M6 Repair**: In [`notebooks/10_m6_physics_constrained_repair.ipynb`](notebooks/10_m6_physics_constrained_repair.ipynb), the circular evaluation where observer and ground-truth shared identical equations was eliminated. We injected realistic parametric mismatch ($R_{0, true} = 1.15 \times R_{0, model}$, $C_{1, true} = 0.80 \times C_{1, model}$) and $15\,\text{mV}$ unmodeled hysteresis noise. The nominal observer now reports **16.80 mV RMSE** against 54.29 mV for naive interpolation (a 69.1% reduction). The +350 mV bias is suppressed to a 16.8 mV residual error. The previous run reported 0.68 mV (98.6%), which only reflected the shared equations; the higher number is the honest one.
2. **Recursive 2RC State Observer for Current Reconstruction**: In [`src/battery_loader/repair_m6.py`](src/battery_loader/repair_m6.py), static Ohm's law inversion was upgraded to a dynamic recursive state observer tracking polarization overpotentials $\hat{V}_{RC1}[k]$ and $\hat{V}_{RC2}[k]$. Reconstructed current RMSE dropped from 1.063 A to **0.141 A** when generator and observer share parameters (the `tests/test_improvements.py` scenario), which meets the $<0.30\,\text{A}$ roadmap target. Under the realistic Notebook 10 scenario (parameter mismatch + 15 mV noise) it dropped from 1.360 A to **0.636 A** (naive interpolation: 2.452 A), so the target is **not yet met** under realistic conditions.
3. **Current-Variance-Adaptive CUSUM Slack**: In [`src/battery_loader/fusion_m3.py`](src/battery_loader/fusion_m3.py), dynamic slack $K[k] = K_0 + \alpha \cdot \sigma_I[k]$ was implemented in `CUSUMDetector` to accommodate aggressive acceleration/regen current transients without triggering false alarms.
4. **Operational State Machine Gating**: In [`src/battery_loader/fusion_m3.py`](src/battery_loader/fusion_m3.py), `handle_state_transition()` was added to gate drift accumulators across `Drive`, `Charge`, and `Park` operating regimes.
5. **Sample Size Expansion ($N=500$ Evaluation Windows)**: Across [`notebooks/07_m3_advanced_fusion.ipynb`](notebooks/07_m3_advanced_fusion.ipynb), [`notebooks/08_level_E_explainable_AI.ipynb`](notebooks/08_level_E_explainable_AI.ipynb), and [`notebooks/09_m5_root_cause_diagnosis.ipynb`](notebooks/09_m5_root_cause_diagnosis.ipynb), evaluation datasets were scaled five-fold to 500 windows (200 Clean, 150 Macro, 150 Micro, plus 50 LFP), ensuring $N \ge 25$ samples per class and warning-free 5-Fold Stratified Cross-Validation. The larger sample changed the headline numbers. Advanced M3 accuracy went from 100% to 97.2% with a 7.0% clean false-positive rate (it had been 0%). M5 cross-validated accuracy went from 69.0% (family) / 78.0% (origin) to 100% / 100%. All windows in Notebooks 07–09 are synthetic.
   * *Caveat found during re-verification:* the CUSUM detector is never reset between cohorts, and attack windows are streamed after all clean ones. None of the 150 micro-attack windows crossed the single-window threshold; they are all flagged only because the statistic carried over from the macro-attack cohort (it stayed above ~1,900 against a threshold of 4.5). Resetting the detector per stream or interleaving cohorts is needed before the micro-attack result can be claimed. **Fixed in v3.0:** the detector is now reset per stream and streams are interleaved; micro-attack TPR is 70 %.
6. **Elimination of Magic Constants via Adaptive Statistical Envelopes**: In [`src/battery_loader/diagnosis_m5.py`](src/battery_loader/diagnosis_m5.py), hardcoded constants (`0.05`, `4.5`, `0.01`) were replaced with dynamically calibrated $(\mu + 3\sigma)$ baseline envelopes via `get_adaptive_threshold()`.

The remaining sections below detail the **open physical and multi-cell challenges** prioritized for future production integration.

---

## Table of Contents
- [1. Open Architectural Challenges](#1-open-architectural-challenges)
  - [1.1 Pack-Level Multicell Constraints vs. Single-Cell Abstraction](#11-pack-level-multicell-constraints-vs-single-cell-abstraction)
  - [1.2 The LFP Chemistry Observability Challenge (The Flat Plateau)](#12-the-lfp-chemistry-observability-challenge-the-flat-plateau)
- [2. Prioritized Implementation Roadmap](#2-prioritized-implementation-roadmap)
  - [2.1 Remaining Work](#21-remaining-work-after-the-real-data-redesign)
- [3. Conclusion](#3-conclusion)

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

> **Status (15 Oct 2026): implemented** in `pack_m1.py` and evaluated in Notebook 11. See the P1 results above.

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

> **Status (15 Oct 2026): implemented** as the plateau-aware M1 oracle (points 1 and 2 above, plus the thermal check from point 3). See the P1 results above.

---

## 2. Prioritized Implementation Roadmap

| Priority | Focus Area | Description | Status (15 Oct 2026) |
| :---: | :--- | :--- | :--- |
| **P0** | **Evaluation hygiene** | Seed PyTorch in Notebook 07; reset `CUSUMDetector` per stream; compute M5 agreement. | **Done.** Reproducible; numbers corrected (see above). |
| **P1** | **Multicell Pack Invariants** | $\sum V_{cell, i} = V_{pack}$ and shared-current checks. | **Done** (synthetic pack). Real pack telemetry still needed. |
| **P1** | **LFP Plateau Observability** | Pulse impedance $\|\Delta V / \Delta I\|$ + thermal check on the plateau. | **Done** in the single-window oracle. |
| **P2** | **INT8 Model Quantization** | ONNX INT8 export of the TCN and Mamba SSM. | **Done** on the trained models: TCN 0.35 MB, +0.07 MAE points; Mamba gains nothing from INT8. |

### 2.1 Remaining Work (future scope of the major project)

Done in the strengthening pass: multi-cycle detection, full-discharge labels (Farasis 7.9 → 3.1–3.4 % RMSE), ICA and 1D-CNN SOH baselines, an EKF χ² detector baseline, repeated seeds, a cross-dataset check, and learned physical rules for the two-view check (29.5 → 92.9 % agreement). Remaining:

1. **XJTU twin.** The linear twin misses XJTU's end-of-discharge knee and constant-voltage phase (residual spikes to 600 mV), so small attacks are near chance on XJTU; only voltage limits catch ≥ 25 mV biases. Excluding the voltage extremes from the test was tried on validation (mean AUC 0.58 → 0.61) and not adopted; a non-linear OCV term near the cut-offs is the next candidate.
2. **Cross-dataset generalisation.** SOH models trained on one lab's data fail on another's (RMSE 10–29 %), because test protocols and charge rates change the curve shape. Domain adaptation or protocol-normalised features are needed before deployment on unseen protocols.
3. **Farasis.** Without capacity or time channels its cycles are reconstructed from current; test RMSE 3.1 % with a wide CI (1.1–8.8 %). A per-cell completeness test or the original cycle annotations would firm this up.
4. **No clock in Stanford and Farasis.** Both are used for SOH only; time-domain results (detection, repair) cover HUST and XJTU, plus Tier C for false alarms.
5. **Wider literature comparison.** Baselines here: ICA and a 1D CNN for SOH; EKF χ², ARX innovations and voltage limits for detection. Re-implementing specific published architectures on the same split would complete the comparison.
6. **Test-set size.** XJTU has 4 test cells and Farasis 6; confidence intervals are reported and wide.
7. **Pack-level checks** (Notebook 11) remain a simulation: no dataset contains pack recordings.

## 3. Conclusion

The framework now stands on real data. M2 estimates SOH from partial voltage-aligned curves with 1.2–1.4 % RMSE (R² ≥ 0.96) on held-out cells of three datasets, and a leakage ablation shows it uses curve shape rather than the capacity endpoint. A per-cell physics twin gives M3 a millivolt-level residual that detects voltage, current and coordinated attacks on HUST with AUC up to 0.96–1.00 where standard baselines are at chance, with 0–1.4 % false alarms on genuine ageing, and lets M6 rebuild long voltage gaps about five times more accurately than interpolation. Multi-cycle accumulation raises detection of small persistent attacks on HUST to 76–86 % at about 1 % false alarms, and learned physical rules make the two diagnostic views agree on 92.9 % of cases. The open items in Section 2.1 (chiefly the XJTU twin and the clock-less datasets) are stated with their measured size as future scope.
