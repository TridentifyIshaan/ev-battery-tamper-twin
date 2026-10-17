# Engineering Self-Critique & Remaining Architectural Roadmap

**EV-Battery-Framework: Advanced Cyber-Physical Security & Battery Intelligence**  
*Document Version: 3.0.0 | Date: 15 October 2026*

---

## Executive Summary & Implemented Milestone Overview

This document provides a forward-looking engineering critique and architectural roadmap for the **EV-Battery-Framework**. The goal is to guide the continued transition of the framework from an advanced cyber-physical research prototype into an automotive-grade, production-deployable platform for Battery Management Systems (BMS).

### Verification Status (re-checked 17 October 2026)

| Item | How it was checked | Result |
| :--- | :--- | :--- |
| Test suite | `PYTHONPATH=src pytest tests/` | 159 passed, 108 skipped (all skips need the 44 GB corpus) |
| Notebooks 07–11 | Re-executed end-to-end locally (Python 3.14, torch 2.14, Apple MPS) | All ran without error. Notebook 07 is now seeded, and two consecutive runs gave identical output |
| Notebook 05 | Executed on Kaggle (GPU T4 x2), Version 6, 16 October 2026 | Ran end to end on the full corpus with the data fixes below; saved outputs are in the notebook |
| Notebooks 01–04 | Not re-executed (saved outputs) | Need the 44 GB Kaggle corpus; none of the code they use changed. Every code cell in every notebook parses |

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
  - [2.1 Remaining Work](#21-remaining-work)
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

### 2.1 Remaining Work

**M2 data fixes found while producing the trained checkpoints (done, 16 October 2026).** Every earlier Notebook 05 run silently dropped all 140 Stanford cells (requesting the absent `test_time` column made pyarrow raise, and the error was swallowed), and labelled each cell with one SOH value computed against an unset 2.0 Ah nominal capacity (HUST/Stanford ≈ 55 %, XJTU ≈ 100 %, Farasis 50 %), so the models largely learned dataset identity. Labels are now per window (`derive_soh_series`: cycle discharge capacity / the cell's initial capacity), Stanford is read, skipped cells are logged with a reason, and the Random Forest baseline is trained on the same windows instead of typed in. Final run: 293 of 294 cells, 4,120 / 440 / 430 windows. Test results: Random Forest RMSE 8.24 % ($R^2$ 0.42), Mamba 9.89 % (0.17), TCN 10.05 % (0.14), Bi-LSTM 10.33 % (0.09); 95 % interval coverage 91.6–95.3 %. The earlier TCN $R^2$ = 0.86 came from the broken labels.

**New or still-open engineering items found while doing P0–P2:**
1. **M2 is NMC-only.** With the oracle fixed, LFP false alarms in the full fusion (98 %) come entirely from M2 disagreeing with the LFP anchor. M2 needs LFP training data or chemistry conditioning, and the fusion needs chemistry-specific discrepancy thresholds.
2. **Stealth micro-attacks** are caught per stream (15 / 15) but only 70 % of windows, after 2–5 windows of delay. Tuning slack and threshold per family, or feeding the CUSUM a lower-noise residual than |SOH_M2 − SOH_M1|, would shorten the delay. The six clean false alarms (3 %) are also CUSUM's.
3. **Small pack faults** (≈30 mV single cell, ≈10 % current gain) need a more accurate pack-voltage reference and temperature-compensated impedance before the tolerances can be tightened.
4. **LFP small voltage bias** (+15 mV) is unobservable on the plateau in a single window. It needs the pack string-sum check or cross-window accumulation.
5. **Current-sensor two-view agreement is 33 %.** Small current scaling does not break any single-window invariant. The pulse-impedance / thermal checks from P1 could feed M5's physical view for NMC as well.
6. **M6 current repair** is still 0.636 A RMSE under parameter mismatch, against the < 0.30 A target. Online parameter adaptation of the observer is the next step.
7. **Mamba ONNX speed.** The ONNX graph unrolls the scan over 512 steps × 3 layers (58 ms FP32 on Kaggle's CPU; INT8 slower at 90 ms). A native selective-scan kernel or a chunked parallel-scan formulation would fix this; the TCN has no such problem.
8. **M2 accuracy on per-window labels is modest.** The best test $R^2$ is 0.42 (Random Forest on window statistics); the sequence models reach 0.09–0.17. The TCN and Mamba were still improving at the 15-epoch limit, so longer training is the first lever.
9. **SOH label noise.** Some Stanford, XJTU and Farasis cells hit the 120 % label cap (a later cycle measured above 1.2 × the first five complete cycles, e.g. formation or partial early cycles). A stricter choice of reference cycles (e.g. the maximum of the first 20 complete cycles) would remove most of this.

---

## 3. Conclusion

P0–P2 are implemented and the final Notebook 05 run is complete. The evaluation is reproducible and fair, and every reported number is measured: M3 89.8 %, stealth micro-attack TPR 70 %, M5 95.5 %, two-view agreement 86.8 %, pack and LFP invariants verified on synthetic data, and M2 trained on all four Tier V datasets with per-window SOH labels (best test $R^2$ 0.42, Random Forest; sequence models 0.09–0.17 with calibrated uncertainty). The TCN quantizes to INT8 at a cost of 0.07 MAE points. The open items in Section 2.1 are research extensions, chiefly better M2 accuracy (longer training, cleaner labels) and LFP coverage in M2.
