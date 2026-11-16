# EV-Battery-Framework: Secure & Explainable Predictive Intelligence for Electric Vehicles

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 199 Passed](https://img.shields.io/badge/tests-199%20passed-brightgreen.svg)]()
[![Corpus: 44GB Parquet](https://img.shields.io/badge/corpus-44GB%20Parquet-orange.svg)]()

> **Detecting, explaining and repairing tampered battery sensor data with per-cell physics twins and data-driven health estimation, measured on real recordings from 353 cells.**

> **Start here: [Section 0, the real-data framework](#0-real-data-framework-final-results)** (Notebooks 12–26) holds the final method and every reported result, measured on held-out real cells; Section 0.7 adds the November 2026 revision for the research paper (detection without a known onset, persistent attacks, stronger baselines, trust-aware SOH). The paper itself is a LaTeX source in [`paper/`](paper/README.md), and [`Ref Docs/Faculty_Comments_Work_Plan.md`](Ref%20Docs/Faculty_Comments_Work_Plan.md) lists the faculty comments still open. Sections 1–8 and 13 cover the repository, data, attack simulator, features and how to run everything. Sections 9–12 are short summaries of superseded work (Notebooks 04–11); their full account, the long file-by-file guide and the weekly log up to 15 October are in [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md). [`EV_Battery_Framework_Notebook_Guide.pdf`](Needs%20to%20be%20updated/EV_Battery_Framework_Notebook_Guide.pdf) is a plain-language walkthrough of Notebooks 01–05 and 12–16 (it predates Notebooks 17–26 and is in `Needs to be updated/`), and [`future_scope.md`](future_scope.md) lists the open items.

---

## 0. Real-Data Framework (Final Results)

Every number in this section is measured on real recordings from the Kaggle corpus. The cell split is fixed (seed 42; 206 training, 44 validation, 44 test Tier V cells). All model choices, voltage windows and alarm thresholds are made on training and validation cells. **Test cells were scored once** by the first version of Notebooks 13–15 and re-scored once after a strengthening pass whose changes were all decided on training/validation cells; both sets of test numbers are reported below.

### 0.1 Pipeline

| Notebook | Runs on | What it does |
| :--- | :--- | :--- |
| [`12_real_data_bundle_export`](notebooks/12_real_data_bundle_export.ipynb) | Kaggle (CPU, ~17 min) | Reads all 294 Tier V cells and 60 Tier C genuine-ageing cells; writes a 205 MB bundle (`outputs/real_bundle/`): per-cycle capacities, voltage-aligned charge/discharge capacity curves Q(V) for 524,504 cycles of 353 cells, full-resolution samples of 25 cycles per cell, and a per-cell audit. |
| [`13_m2_soh_from_aligned_curves`](notebooks/13_m2_soh_from_aligned_curves.ipynb) | Laptop | **M2:** SOH from partial voltage windows of the aligned curves. |
| [`14_m3_twin_detection`](notebooks/14_m3_twin_detection.ipynb) | Laptop | **M1:** a physics twin per cell; **M3:** attack detection from the twin residual, against two baselines. |
| [`15_m4_m5_real_diagnosis`](notebooks/15_m4_m5_real_diagnosis.ipynb) | Laptop | **M4/M5:** tampered-vs-clean and attack-type/subsystem diagnosis, cell-grouped cross-validation. |
| [`16_m6_real_repair`](notebooks/16_m6_real_repair.ipynb) | Laptop | **M6:** reconstruction of missing or quarantined voltage over 1–30 min gaps. |

Library code: `bundle.py`, `soh_curves.py`, `twin.py`, `detect.py` in `src/battery_loader/`. Download the bundle from the Notebook 12 Kaggle output into `outputs/real_bundle/` to re-run Notebooks 13–16.

### 0.2 M2: SOH estimation (test cells)

**Label:** cycle discharge capacity / the cell's reference capacity (median of complete cycles 2–11); only cycles whose discharge reaches the dataset's deep-discharge voltage are labelled (partial discharges under-measure capacity; the limit comes from training cells). **Input:** a partial voltage window per dataset (covered by ≥ 90 % of training cycles, outer 20 % trimmed), charge measured from the window start, so the input never contains the cycle's capacity. The model per dataset is chosen on validation among a linear model, gradient boosting and a 1D CNN (published-style deep model on the same curves). **Baselines:** the classic incremental-capacity (ICA) method — dQ/dV peak height and position plus charge moved, ridge regression — and the 1D CNN, on the same windows and cells.

| Dataset | Selected model | Test cells | Test cycles | RMSE (95 % CI, cell bootstrap) | RMSE over 5 seeds | MAE | R² | ICA baseline RMSE (R²) | 1D CNN RMSE (R²) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stanford | Gradient boosting | 20 | 15,280 | **1.44 %** (0.53–2.34) | 1.42 ± 0.03 | 0.71 % | **0.970** | 2.21 % (0.93) | 2.02 % (0.94) |
| HUST | Gradient boosting | 13 | 25,998 | **1.20 %** (0.74–1.54) | 1.21 ± 0.01 | 0.89 % | **0.974** | 2.31 % (0.91) | 1.37 % (0.97) |
| XJTU | Gradient boosting | 4 | 1,506 | **0.71 %** (0.39–0.93) | 0.71 ± 0.00 | 0.57 % | **0.984** | 2.14 % (0.86) | 1.32 % (0.95) |
| Farasis | 1D CNN | 6 | 4,273 | 3.42 % (0.83–7.78) | 3.21 ± 0.23 | 2.49 % | 0.672 | 7.51 % (−0.58) | 3.42 % (0.67) |
| **All test cells** | | 43 | 47,057 | **1.60 %** (1.02–2.12) | | 0.97 % | **0.958** | | |

Gradient boosting on the curve features roughly halves the ICA baseline's error and beats the deep 1D CNN on the same inputs (Stanford, HUST, XJTU); results are stable across seeds. For Farasis the CNN was best on validation (1.87 vs 3.39 % RMSE) and was therefore selected; on test it scored 3.42 % (gradient boosting would have scored 3.14 %).

**Cross-dataset transfer does not work yet.** Training on one dataset and testing on another of the same chemistry gives RMSE 10–29 % (Stanford → HUST 10.0 %, HUST → Stanford 14.7 %, XJTU → Farasis 15.6 %, Farasis → XJTU 28.8 %): different labs' test protocols and charge rates change the curve shape, so a deployed model needs data from the target protocol (domain adaptation is future work). A leakage ablation on validation (full-range curves that reach the cut-off voltage) gives almost the same error as the partial windows (e.g. HUST 0.684 vs 0.696 % RMSE), so the model estimates SOH from curve shape, not from the capacity endpoint. Farasis records neither capacity nor time, so its cycles are reconstructed from current and its result is the least certain (wide CI). The earlier window-based M2 (Notebook 05) reached R² 0.09–0.17.

*Test-set use:* the test cells were first scored by an earlier version of Notebook 13 (all complete cycles labelled; test RMSE Stanford 1.43, HUST 1.20, XJTU 1.15, Farasis 7.93 %). The full-discharge label rule, the baselines (ICA, 1D CNN as a validation-selected candidate), seed repeats and the cross-dataset check were then added, each decided on training/validation cells, and the test cells re-scored.

### 0.3 M1 + M3: per-cell physics twin and attack detection (test cells)

The twin is a linear equivalent-circuit model per cell (voltage-vs-charge curve over Coulomb-counted charge, ohmic and RC terms), refitted on the cell's two previous regular cycles and run open-loop from current. The detector is a robust (median/MAD) shift and CUSUM test on its residual. Attacks start at 30 % of a cycle. Thresholds: 1 % false alarms on clean validation cycles. Datasets with real time stamps only (HUST 13 test cells, XJTU 4); Stanford and Farasis have no clock.

AUC on HUST test cells (0.5 = chance):

| Attack | Twin (this work) | EKF χ² (SOC observer) | ARX innovations | Voltage limits |
| :--- | :---: | :---: | :---: | :---: |
| Voltage bias 15 / 25 / 50 mV | **0.84 / 0.96 / 1.00** | 0.57 / 0.68 / 0.86 | 0.52 / 0.52 / 0.55 | 0.45 / 0.94 / 0.99 |
| Voltage drift 25 / 50 mV | **0.77 / 0.95** | 0.54 / 0.69 | 0.52 / 0.54 | 0.45 / 0.71 |
| Current gain 2 / 5 / 10 % | **0.69 / 0.97 / 1.00** | 0.51 / 0.54 / 0.62 | 0.49 / 0.49 / 0.48 | 0.50 / 0.50 / 0.50 |
| Current offset 1 / 2 % | **0.87 / 0.96** | 0.50 / 0.52 | 0.51 / 0.51 | 0.50 / 0.50 |
| Coordinated (current + matching ohmic voltage) 5 / 10 % | **0.96 / 1.00** | 0.52 / 0.56 | 0.48 / 0.47 | 0.52 / 0.57 |
| Frozen voltage | **1.00** | 0.99 | 0.00 | 0.45 |

The EKF baseline uses the same per-cell twin as its measurement model but re-estimates the state of charge from every voltage sample, as a BMS SOC observer does; it therefore absorbs current-sensor and slowly growing voltage errors into its SOC estimate. It also raises more false alarms on clean HUST test cycles (4.6 % vs 1.0 % for the twin at validation thresholds).

At the 1 %-false-alarm threshold the combined detector (twin OR voltage limits) catches 88 % of 10 % current-gain attacks and 82 % of 50 mV biases on HUST within a single cycle, but 22–26 % of 25 mV biases and 5 % gain errors; the twin alone, at its own threshold, catches 33 % and 38 % of these (the 1-cycle column below).

**Multi-cycle detection.** A persistent attack affects every cycle, so per-cycle twin scores are accumulated with a CUSUM over runs of N successive evaluation cycles (threshold: 1 % false alarms over clean validation runs). Share of runs flagged on HUST test cells:

| Attack | 1 cycle | 3 cycles | 5 cycles |
| :--- | :---: | :---: | :---: |
| Clean (false alarms) | 1.0 % | 1.8 % | 1.4 % |
| Voltage bias 25 mV | 33 % | 71 % | **79 %** |
| Voltage drift 50 mV | 34 % | 72 % | **80 %** |
| Current gain 5 % | 38 % | 80 % | **84 %** |
| Current offset 2 % | 44 % | 80 % | **86 %** |
| Coordinated 5 % | 31 % | 70 % | **76 %** |
| Current gain / bias ≥ 10 % / 50 mV | 94 % | 100 % | **100 %** |

Clean test false alarms (combined detector): HUST 1.0 %, XJTU 5.4 %. **False alarms on genuine ageing** (Tier C: SDU, SNL_LFP, UL_Purdue, RWTH): 0–2.4 % for the twin and 0–1.4 % for the combined detector. On **XJTU** the twin is near chance for small attacks (its end-of-discharge knee and constant-voltage phase are not captured by the linear twin); only the voltage-limit check detects biases of 25 mV and more (AUC 0.89–0.96).

### 0.4 M4 + M5: explanation and diagnosis (test cells)

Classes are balanced and M4's threshold is set from cell-grouped cross-validation on training cells (5 % false alarms).

| | Result |
| :--- | :--- |
| M4 tampered vs clean | AUC **0.92**, false alarms **2.3 %**, detection 71 %, balanced accuracy 0.85 |
| M5 on cycles the detector flagged | attack family **97.1 %**, subsystem **96.3 %** |
| M5 on all attacked cycles | family 76.4 %, subsystem 77.7 % |
| Two-view agreement (classifier vs physical rules) | **92.9 %**; both views agree and are correct on 91.4 % |

The **physical view** is a depth-3 decision tree trained on the twin's residual signature only, so it reads as physical rules: frozen voltage variability → CAN-bus freeze; residual shift with a growing slope (error accumulating through Coulomb counting) → current sensor; residual shift without slope → voltage sensor. The strongest evidence for M4 is the twin's residual shift (permutation importance 0.24). A first run without class balancing flagged 77 % of clean cycles while reporting 96.5 % accuracy, and a first two-view check with hand-written rules agreed on only 29.5 %; both are superseded.

### 0.5 M6: voltage reconstruction (test cells)

Median RMSE over the gap (mV):

| Gap | HUST interpolation | HUST twin (bridged) | XJTU interpolation | XJTU twin (bridged) |
| :---: | :---: | :---: | :---: | :---: |
| 1 min | **0.3** | 0.6 | **0.0** | 0.1 |
| 5 min | 15.7 | **8.4** | **0.1** | 0.9 |
| 15 min | 153.5 | **33.3** | **3.0** | 5.3 |
| 30 min | 142.8 | **29.8** | 187.6 | **34.4** |

For long gaps the twin beats interpolation on 97–100 % of gaps (about 5× lower error); for short gaps, or gaps without load changes, interpolation is as good or better. The causal twin (no data after the gap, usable live) stays at 35–39 mV for 15–30 min gaps.

### 0.6 Robustness checks and runtime (added 24 October 2026, after the minor-project submission)

[`notebooks/17_robustness_and_runtime.ipynb`](notebooks/17_robustness_and_runtime.ipynb) re-scores every timed Tier V cell with the Notebook 14/15 settings and reproduces the saved fixed-split results exactly (detection AUCs to 1e-16, M4 AUC 0.9220, HUST SOH RMSE 1.2028 %). No model, design choice or number in Sections 0.2–0.5 changes. Intervals are 95 %, from 2,000 resamples of whole cells. Full tables: [`outputs/robustness/robustness_report.md`](outputs/robustness/robustness_report.md).

**Confidence intervals, fixed split (HUST, 13 test cells).** The twin beats the EKF on every attack: the paired interval for the AUC difference is above zero in all 13 cases.

| Attack | Twin AUC | EKF AUC | Twin − EKF |
| :--- | :---: | :---: | :---: |
| Voltage bias 15 mV | 0.84 (0.77–0.90) | 0.57 (0.53–0.63) | +0.27 (+0.17 to +0.35) |
| Voltage bias 25 mV | 0.96 (0.92–0.98) | 0.68 (0.62–0.74) | +0.28 (+0.20 to +0.34) |
| Current gain 5 % | 0.97 (0.95–0.99) | 0.54 (0.51–0.58) | +0.43 (+0.39 to +0.47) |
| Current offset 2 % | 0.96 (0.94–0.98) | 0.52 (0.50–0.55) | +0.44 (+0.40 to +0.47) |
| Coordinated 5 % | 0.96 (0.94–0.98) | 0.52 (0.50–0.54) | +0.44 (+0.41 to +0.46) |

Other intervals: twin false alarms on clean HUST test cycles 1.0 % (0–3.1 %); five-cycle detection of a 25 mV bias 79 % (64–93 %) and of a 5 % gain error 84 % (70–96 %); M4 AUC 0.92 (0.89–0.95), false alarms 2.3 % (0–4.7 %); M5 subsystem on alarms 96.3 % (95.0–97.7 %). On the four XJTU test cells the twin's small-attack AUCs are 0.43–0.64 and several intervals lie *below* 0.5 (5 % coordinated 0.43, 0.33–0.44; 5 % gain 0.44, 0.38–0.45): the linear twin's errors at the XJTU voltage extremes make attacked cycles score lower than clean ones, which is stronger than "near chance".

**Five-fold cross-validation over all cells (3 repeats).** SOH, same pipeline and model as Section 0.2, choices re-made on the training folds:

| Dataset | Cells | CV RMSE (mean ± sd over repeats) | Fixed split |
| :--- | :---: | :---: | :---: |
| Stanford | 139 | 1.18 ± 0.10 % | 1.44 % (20 cells) |
| HUST | 77 | 0.79 ± 0.02 % | 1.20 % (13 cells) |
| XJTU | 39 | 1.07 ± 0.06 % | 0.71 % (4 cells) |
| Farasis | 30 | 2.88 ± 0.43 % | 3.42 % (6 cells) |

The four-cell XJTU test set was easier than the dataset as a whole; the other datasets do slightly better under CV because more cells train each model. XJTU's eight `Sim_satellite` cells never discharge fully, so they carry no SOH labels (also in Section 0.2). Detection AUC over all 77 HUST cells agrees with the 13-cell results within a few hundredths, with much tighter intervals (15 mV bias 0.83, 0.82–0.86; 5 % gain 0.96, 0.95–0.97; 5 % coordinated 0.94, 0.93–0.96). With the alarm threshold set on the training folds, the twin flags 52 % of 25 mV biases and 61 % of 5 % gain errors in a single HUST cycle at 1.1 % false alarms.

**Leave one protocol group out.** HUST cells fall into 10 groups and XJTU cells into 5, by name; each group was held out in turn.
* **HUST generalises to unseen discharge protocols:** SOH RMSE 0.61–0.89 % for every held-out group, and twin AUC 0.90–0.99 for 25 mV biases, 0.93–1.00 for 5 % gain errors and 0.91–0.99 for 5 % coordinated attacks (EKF 0.48–0.75), with 0–3.3 % false alarms.
* **XJTU does not:** SOH RMSE 3.6–8.4 % on a held-out protocol (against 1.07 % in CV), because its groups differ in both charge (2.4–3.7 A) and discharge (1.3–4 A) rate. The within-dataset XJTU result therefore relies on the test protocol also appearing in training, the same limitation as cross-dataset transfer (`future_scope.md`, item 2).

**Runtime per cycle** (Apple M5 laptop CPU, single process; median, with p95 in brackets; a HUST cycle has about 670 samples and lasts 56 min):

| Stage | HUST | XJTU |
| :--- | :---: | :---: |
| M1 twin fit on two history cycles | 2.1 ms (2.7) | 3.1 ms (3.9) |
| M3 twin score | 4.1 ms (5.2) | 5.2 ms (6.7) |
| M2 SOH (features + prediction, one cycle) | 18.9 ms (58.4) | 28.0 ms (59.6) |
| M6 bridged repair, 15-min gap | 4.1 ms (4.9) | 5.2 ms (6.6) |
| EKF χ² baseline | 20.0 ms (30.1) | 34.3 ms (61.0) |

All stages together take well under 0.1 s per cycle, against cycles that last about an hour. The twin is about five times faster than the EKF baseline. Because each cycle is scored when it ends, an attack that starts 30 % into a cycle is flagged about 39 min later on HUST (75 min on XJTU), or about 4.4 h for five-cycle accumulation over consecutive HUST cycles. These delays are derived from cycle length, not measured on a live stream.

### 0.7 Paper revision: onset, persistent attacks, stronger baselines, trust-aware SOH (November 2026)

Added in response to the faculty review of Research Paper Draft 6. Same split, thresholds at 1 % false alarms on clean validation cycles, test cells scored once. Library code: `detect.py` (onset-free scoring, refit strategies, `ekf_trace`), `baselines.py`, `soh_curves.stream_curves`; the consecutive-cycle data comes from a second Kaggle export (Notebook 21: 390 cells, six runs of ten consecutive cycles per cell, in `outputs/real_bundle_runs/`).

**Detection without a known onset** ([Notebook 19](notebooks/19_detection_without_known_onset.ipynb), `outputs/m3_onset/`). Sections 0.3 and 0.6 standardise the residual on the clean part of the cycle before an onset at 30 %. The onset-free score takes its reference only from the two history cycles and scores the whole cycle. With the attack still at 30 % the mean HUST AUC over the main settings is 0.935 (0.932 with a known onset); with the attack from the first sample, at a random point or in an earlier cycle it is 0.86–0.87, against 0.61–0.67 for the default EKF. Current gain errors present from the first sample are hard to detect (AUC 0.32 for 2 %, 0.70 for 5 %, 0.68 for 5 % coordinated). Clean false alarms: twin 1.5 %, EKF 6.2 % (HUST); Tier C 0–2.4 % (twin), 0–1.9 % (combined).

**Why the EKF misses current attacks** ([Notebook 24](notebooks/24_ekf_absorbs_current_error.ipynb), `outputs/m3_theory/`). Under a constant current gain error the EKF's charge-offset state follows the Coulomb-count drift and its innovation settles at a constant a/K, while the open-loop residual grows with accumulated charge (proposition and proof in the paper's appendix). On 195 HUST test cycles with a 5 % gain from the first sample the EKF absorbed the drift almost exactly (median absorbed share 1.000, IQR 0.996–1.003), and the twin residual departed 5.5–6.9 times more than the EKF innovation (95th-percentile departure 102 mV vs 16.5 mV).

**Stronger baselines** ([Notebook 23](notebooks/23_stronger_baselines.ipynb), `outputs/m3_baselines/`). Mean onset-free AUC over the same settings:

| Detector | HUST, onset 30 % | HUST, from start | HUST clean FA | XJTU, from start |
| :--- | :---: | :---: | :---: | :---: |
| Twin (this work) | **0.94** | 0.86 | 1.5 % | 0.65 |
| SoC check (Coulomb count vs voltage-read charge) | 0.89 | **0.96** | 2.1 % | 0.69 |
| EKF, default | 0.63 | 0.66 | 6.2 % | 0.48 |
| EKF, tuned on validation | 0.82 | 0.78 | 5.1 % | 0.54 |
| Bias-state EKF, tuned | 0.81 | 0.82 | 0.5 % | 0.60 |
| Isolation forest (raw-cycle statistics) | 0.72 | 0.79 | 1.5 % | 0.72 |

The tuned EKF (process noise 10× lower, measurement noise 10× higher) detects a 5 % gain or coordinated attack at 30 % with AUC 0.95, so "the EKF stays near chance" holds only for the default setting. The SoC check, which like the twin is built from the history cycles and is not corrected by measured voltage, beats the twin when the attack covers the whole cycle (2 % gain from the start: 0.74 vs 0.32), while the twin is stronger with the attack at 30 % and for small current attacks starting mid-cycle. The two open-loop checks are complementary.

**Persistent attacks and the refit** ([Notebook 20](notebooks/20_persistent_attack_and_refit.ipynb) on stored cycles, [Notebook 26](notebooks/26_persistent_attack_consecutive_cycles.ipynb) on consecutive cycles). The twin is refitted on the two previous cycles, so a persistent attack enters its history. A *naive* refit learns it after one cycle (5 % gain on consecutive HUST cycles: 100 % of first attacked cycles flagged, 33 % of second, 1 % after). On the stored cycles, which lie far apart in each cell's life, a *gated* refit (history only from cycles that passed detection) locked out in 3 of 13 clean HUST cells and an early *anchor* twin drifted with ageing. On runs of ten consecutive cycles (13 HUST and 4 XJTU test cells, 102 runs) the gated refit did not lock out (2 of 102 clean runs rejected any cycle) and kept flagging every attacked cycle of a 5 % gain or coordinated attack and 91–92 % of a 25 mV bias, with no clean false alarm in five-cycle windows; the anchor twin did almost as well. On XJTU the gated refit caught at most 38 % of runs apart from the voltage freeze. Behaviour over hundreds of cycles of ageing is untested.

**Trust-aware SOH** ([Notebook 25](notebooks/25_trust_aware_soh.ipynb), `outputs/m2_gate/`). Each HUST and XJTU test cycle (299 and 85) was scored clean and under attack with Q(V) curves rebuilt from the cycle's samples (charge integrated from the possibly falsified current). The SOH gate withholds the estimate when the onset-free twin flags the cycle. On HUST a 50 mV bias moved SOH by a median 8.8 points and a voltage freeze by 4.5 points, and all of these estimates were withheld; small current attacks pass the gate (2 % gain: median shift 0.45 points, harmful shift above 1 point on 28 % of cycles, all released). On XJTU the gate withholds only the voltage freeze.

**Twin near the cut-off voltages** ([Notebook 22](notebooks/22_twin_near_cutoff.ipynb), `outputs/m1_cutoff/`). Extra knots in the outer 20 % of the charge range plus a 10 % voltage-edge mask raise onset-free AUC (HUST 0.86–0.94 → 0.89–0.99; XJTU 0.56–0.67 → 0.61–0.69) but raise clean false alarms to about 5 % (Tier C up to 8.6 %); XJTU stays near chance. Kept as an option, not the reported twin.

---

## Table of Contents
0. [Real-Data Framework (Final Results)](#0-real-data-framework-final-results)
1. [Repository Structure & Sequential File Execution Guide](#1-repository-structure--sequential-file-execution-guide)
2. [Executive Overview & Core Thesis](#2-executive-overview--core-thesis)
3. [End-to-End System Architecture (The 8-Stage Pipeline)](#3-end-to-end-system-architecture-the-8-stage-pipeline)
4. [The Two Independent Judges Principle (M1 vs. M2)](#4-the-two-independent-judges-principle-m1-vs-m2)
5. [Universal Dataset Corpus & Strict Trust Tiers](#5-universal-dataset-corpus--strict-trust-tiers)
6. [Tier F Attack & Sensor Fault Simulator](#6-tier-f-attack--sensor-fault-simulator)
7. [Feature Factory & Physical Consistency Oracle](#7-feature-factory--physical-consistency-oracle)
8. [Model M1: Physics & Chemistry Trust Anchor Calibration](#8-model-m1-physics--chemistry-trust-anchor-calibration)
9. [Model M2 Phase I: Tabular Bake-Off & The Fatal Shortcomings of GBDTs (superseded, summary)](#9-model-m2-phase-i-tabular-bake-off--the-fatal-shortcomings-of-gbdts)
10. [Model M2 Phase II: Deep Learning & State-Space Models (superseded, summary)](#10-model-m2-phase-ii-deep-learning--state-space-models)
11. [Model M3: Hybrid Physics-AI Fusion & Dual-Judge Arbitration (superseded, summary)](#11-model-m3-hybrid-physics-ai-fusion--dual-judge-arbitration)
12. [Model M4, M5 & M6: Explainability, Diagnosis & State Reconstruction (superseded, summary)](#12-model-m4-m5--m6-explainability-diagnosis--state-reconstruction)
13. [Codebase Architecture & Turnkey Execution](#13-codebase-architecture--turnkey-execution)
14. [Project Chronology & Milestone Log](#14-project-chronology--milestone-log)
15. [Future Scope](#15-future-scope)

---

## 1. Repository Structure & Sequential File Execution Guide

The codebase is organized as an end-to-end cyber-physical battery intelligence pipeline. Data flows sequentially from raw multi-lab ingestion through trust-tier quarantine gating (enforced in code), physical anchor calibration, adversarial simulation, state-space sequence modeling, explainability, and automated verification.

### Repository Tree Organization

```text
EV-Battery-Framework/
├── requirements.txt                         # Step 0: Python dependencies & runtime environment
├── requirements-lock.txt                    # Exact versions used for the reported local runs
├── ruff.toml                                # Lint settings
├── .github/workflows/checks.yml             # CI: lint + tests + coverage on every push
├── tools/                                   # Step 0: Data preparation tooling & notebook builders
│   ├── ingest_batteryarchive.py             # Converts Battery Archive ZIPs into standard Parquet
│   ├── check_duplicates.py                  # Anti-leakage cross-dataset duplicate checker
│   ├── export_m2_int8.py                    # INT8 export of the Notebook 05 models
│   └── build_notebook_12.py … _26.py        # Generate Notebooks 12–26 (nbformat)
├── scratch/                                 # Document builders
│   ├── build_notebook_guide.py              # Builds EV_Battery_Framework_Notebook_Guide.pdf (Chrome + pypdf)
│   ├── build_quality_checklist.py           # Builds Software_Quality_Checklist.pdf
│   └── build_research_paper.py              # Diagram SVGs used by paper/export_figures.py
├── paper/                                   # Research paper (IEEE, LaTeX; build with Tectonic)
│   ├── main.tex, main.pdf                   # Source and current build
│   ├── export_figures.py                    # Copies plots, draws diagrams, writes tables from outputs/
│   └── figures/, *_table.tex                # Generated; never edited by hand
├── src/battery_loader/                      # Core Package: Telemetry ingestion & model engine
│   ├── schema.py                            # Step 1: CellRef, TrustTier, Canonical columns
│   ├── registry.py                          # Step 1: Dataset specifications & unit scaling
│   ├── sources.py                           # Step 1: Dynamic dataset location discovery
│   ├── adapters.py                          # Step 1: 17 laboratory schema converters
│   ├── loader.py                            # Step 1: Streaming Parquet loader & quarantine guard
│   ├── __init__.py                          # Public API exports for downstream modules
│   ├── attacks.py                           # Step 2: 11 cyberattack & sensor fault generators
│   ├── features.py                          # Step 3: SOC, SOH, R_int, dQ/dV feature extractors
│   ├── physics_m1.py                        # Step 4: 2RC ECM, Thermal, & Arrhenius trust anchor
│   ├── models_m2.py                         # Step 5: Cell-level splitting & tabular baselines
│   ├── sequence_dataset.py                  # Step 5: Constant-RAM PyTorch streaming datasets
│   ├── sequence_models.py                   # Step 5: TCN, Bi-LSTM + Attn, Mamba SSM architectures
│   ├── training_m2.py                       # Step 5: Deep learning M2Trainer with live memory profiler
│   ├── fusion_m3.py                         # Step 6: Stage 5 Hybrid Physics-AI residual fusion & arbitration
│   ├── diagnosis_m5.py                      # Step 7: Stage 7 Root-Cause Diagnostic Classifier & Two-View Engine
│   ├── repair_m6.py                         # Step 8: Stage 8 Physics-Constrained Self-Healing State Reconstruction
│   ├── pack_m1.py                           # P1: Series-string invariants (string sum, shared current)
│   ├── export_m2.py                         # P2: M2 ONNX FP32 / INT8 export & benchmarking
│   ├── bundle.py                            # Real data: bundle export (Kaggle) and loading
│   ├── soh_curves.py                        # Real data: M2 SOH from partial aligned curves, baselines
│   ├── twin.py                              # Real data: per-cell physics twin (M1)
│   ├── detect.py                            # Real data: M3 detection, EKF/ARX baselines, onset-free scoring, refit strategies
│   ├── baselines.py                         # Real data: tuned/bias EKF, SoC check, isolation forest
│   ├── real_m3.py                           # Real-data window loader & calibration (first real-data check)
│   └── standin.py                           # Format-faithful stand-in cells for tests and dry runs
├── notebooks/                               # Notebook pipelines (run in numeric order)
│   ├── 01_attack_simulation_tier_f.ipynb    # Step 2: Adversarial attack sweeps on Tier F
│   ├── 02_features_and_tier_c_corpus.ipynb  # Step 3: Feature extraction & Tier C harvesting
│   ├── 03_m1_physics_calibration.ipynb      # Step 4: Offline M1 physics calibration on Tier T
│   ├── 04_m2_baseline_bakeoff.ipynb         # Step 5: Kaggle GBDT baseline tournament & OOM test
│   ├── 05_m2_deep_learning_ssm.ipynb       # Step 5: Window-based deep M2 (superseded by 13)
│   ├── 12_real_data_bundle_export.ipynb     # Real data: Kaggle export of the real-data bundle
│   ├── 13_m2_soh_from_aligned_curves.ipynb  # Real data: M2 SOH from partial aligned curves
│   ├── 14_m3_twin_detection.ipynb           # Real data: M1 per-cell twin + M3 detection
│   ├── 15_m4_m5_real_diagnosis.ipynb        # Real data: M4/M5 explanation & diagnosis
│   ├── 16_m6_real_repair.ipynb              # Real data: M6 voltage reconstruction
│   ├── 17_robustness_and_runtime.ipynb      # Real data: CIs, cross-validation, leave-one-group-out, runtime
│   ├── 18_paper_figures.ipynb               # Paper figures from saved outputs
│   ├── 19_detection_without_known_onset.ipynb  # Onset-free detection (history reference)
│   ├── 20_persistent_attack_and_refit.ipynb # Persistent attacks, refit strategies (stored cycles)
│   ├── 21_consecutive_cycle_bundle_export.ipynb  # Kaggle export of runs of consecutive cycles
│   ├── 22_twin_near_cutoff.ipynb            # Twin options near the cut-off voltages
│   ├── 23_stronger_baselines.ipynb          # Tuned EKF, bias EKF, SoC check, isolation forest
│   ├── 24_ekf_absorbs_current_error.ipynb   # Check of the EKF absorption proposition
│   ├── 25_trust_aware_soh.ipynb             # SoH shift under attack and the SoH gate
│   ├── 26_persistent_attack_consecutive_cycles.ipynb  # Refit strategies on consecutive cycles
│   ├── 27_cross_cell_consistency.ipynb      # Neighbour and string-sum checks on a simulated string
│   ├── 28_adaptive_attackers.ipynb          # OCV-consistent attacker, stealth drift, replay
│   ├── 29_more_cycles_and_drive_profile.ipynb  # Consecutive cycles (3x more cycles) and random-walk cells
│   ├── 30_poisoned_imputer.ipynb            # GRU imputer with poisoned training data vs the twin
│   ├── 31_tier_c_drift.ipynb                # Twin drift and false alarms by SoH range on Tier C
│   ├── 32_unknown_attack_family.ipynb       # 'Unknown' output of the family classifier, leave-one-family-out
│   ├── 33_soh_explanation.ipynb             # Which voltage regions drive the SoH estimate
│   ├── 34_few_shot_transfer.ipynb           # Target cells needed to repair cross-laboratory transfer
│   ├── 35_detection_delay.ipynb             # Sliding-window and CUSUM detection delay
│   ├── 36_temperature_resistance.ipynb      # Temperature-dependent resistance for the twin
│   ├── 37_soh_on_random_walk_cells.ipynb    # SoH estimator on random-walk (drive-like) cells
│   ├── 38_xjtu_twin_variants.ipynb          # More twin variants for the XJTU knee
│   ├── 39_detection_on_more_laboratories.ipynb  # Detection on RWTH, SDU, SNL LFP, UL-Purdue (attacked in-memory copies)
│   └── 40_stealth_cusum_and_drive_cell.ipynb  # Stealth drift tuned to the CUSUM threshold; CALCE drive-cycle cell
├── tests/                                   # Step 10: Automated Verification (199 passing tests)
│   ├── test_loader.py                       # Schema, SI units, and streaming validation
│   ├── test_batteryarchive.py               # Battery Archive adapters and registry verification
│   ├── test_attacks.py                      # 11 attack families & Tier T quarantine assertions
│   ├── test_features.py                     # Electrochemical feature calculation correctness
│   ├── test_physics_m1.py                   # 2RC ECM, Arrhenius, and Thermal sanity tests
│   ├── test_models_m2.py                    # Anti-leakage splitting & tabular metrics tests
│   ├── test_deep_learning_m2.py             # Phase II streaming datasets & neural model tests
│   ├── test_fusion_m3.py                    # Stage 5 hybrid fusion and arbitration tests (9 tests)
│   ├── test_diagnosis_m5.py                 # Stage 7 M5 root-cause diagnosis tests
│   ├── test_repair_m6.py                    # Stage 8 M6 physics repair tests (6 tests)
│   ├── test_pack_m1.py                      # P1 pack string-sum / shared-current isolation tests
│   ├── test_bundle.py                       # Real-data bundle: time reconstruction, Q(V) curves, segmentation
│   ├── test_real_pipeline.py                # Real-data twin (M1), detection (M3) and SOH-from-curves (M2)
│   ├── test_improvements.py                 # Regression tests for the evaluation-hygiene fixes
│   ├── test_soh_labels.py                   # Per-window SOH labels across all four dataset formats
│   ├── test_window_cache.py                 # Parallel extraction, skipped-cell reporting, cache reuse
│   └── test_export_m2.py                    # P2 ONNX FP32 fidelity & INT8 quantization tests
├── diagrams/                                # System Architecture & Specification Visuals
│   ├── Architecture/                        # 12 SVG blueprints (M1-M6, pipeline, threat model, repo flow)
│   ├── Data Structure/                      # 7 PNG diagrams (trust tiers, capability matrix)
│   └── Tests/                               # 4 PNG diagrams (schema funnels, test distribution)
├── outputs/                                 # Execution artifacts & generated reports
│   ├── real_bundle/                         # Notebook 12 bundle (manifest tracked; download the rest from Kaggle)
│   ├── m2_v2/                               # Notebook 13: SOH results, baselines, cross-dataset, figure
│   ├── m3_v2/                               # Notebook 14: twin config, detection scores, multi-cycle, figures
│   ├── m4_m5_v2/                            # Notebook 15: diagnosis report, test predictions, figure
│   ├── m6_v2/                               # Notebook 16: gap-repair errors, report, figure
│   ├── robustness/                          # Notebook 17: intervals, CV, leave-one-group-out, runtime
│   ├── paper_figures/                       # Notebook 18: figures used by the paper
│   ├── m3_onset/                            # Notebook 19: onset-free detection
│   ├── m3_persistent/, m3_persistent_runs/  # Notebooks 20, 26: persistent attacks and refit strategies
│   ├── real_bundle_runs/                    # Notebook 21 consecutive-cycle bundle (manifest tracked)
│   ├── m1_cutoff/                           # Notebook 22: twin options near the cut-off voltages
│   ├── m3_baselines/                        # Notebook 23: stronger detection baselines
│   ├── m3_theory/                           # Notebook 24: EKF absorption check
│   ├── m2_gate/                             # Notebook 25: trust-aware SOH
│   └── m2_phase2/                           # Notebook 05: deep-model checkpoints & evaluation report
├── Ref Docs/                                # Research Foundation & Academic Defense
│   ├── Academic_Defense_Guide.md            # Comprehensive defense guide & reviewer FAQ
│   ├── Faculty_Comments_Work_Plan.md        # Open faculty comments on Draft 6, with steps
│   └── Research Paper Drafts/               # Drafts 5 and 6 (PDF)
├── Needs to be updated/                     # Documents that predate the November 2026 work
│   ├── EV_Battery_Framework_Notebook_Guide.pdf  # Plain-language walkthrough of Notebooks 01–05 and 12–16
│   └── Project Architecture Overview.pdf
├── Software_Quality_Checklist.pdf           # Quality checklist, evaluated against measured evidence
├── future_scope.md                          # Open items doable with the available data (gap, cause, next step, effort)
├── DEVELOPMENT_HISTORY.md                   # Superseded work (Notebooks 04–11), long file guide, weekly log to 15 Oct
└── README.md                                # Complete unified project master documentation
```

### Files in Order of Use

The tree above gives each file's role. The final pipeline is `bundle.py` → `soh_curves.py` (M2) → `twin.py` + `detect.py` (M1, M3) → Notebooks 15–16 (M4/M5, M6), with the shared loader, schema and attack code underneath. Notebooks 17–26 re-check and extend it (Sections 0.6–0.7), and `paper/export_figures.py` turns their outputs into the paper's figures and tables. A longer file-by-file explanation, written during development, is in [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md#complete-file-by-file-explanation-in-sequence-of-usage).

---

## 2. Executive Overview & Core Thesis

Modern Electric Vehicle (EV) Battery Management Systems (BMS) operate in hostile, safety-critical environments. Telemetry signals—**Voltage ($V$)**, **Current ($I$)**, and **Temperature ($T$)**—stream continuously over Controller Area Network (CAN) buses and cloud IoT telematics. These streams are vulnerable to:
1. **Adversarial Cyberattacks**: False Data Injection Attacks (FDIA), sensor replay, voltage spoofing, and stealth coordinated scaling attacks designed to induce catastrophic thermal runaway or deceive warranty tracking.
2. **Sensor Degradation & Physical Faults**: Sensor drift, ADC dropout, noise bursts, and contact resistance degradation.
3. **Genuine Electrochemical Aging**: Natural capacity fade, solid electrolyte interphase (SEI) growth, and internal resistance growth across diverse second-life and fast-charging regimes.

### The Fatal Flaw of Pure Deep Learning
A purely data-driven model (e.g., standard Neural Networks or Gradient-Boosted Trees) has **zero common sense**. It maps input distributions to statistical targets. When an adversary injects a subtle sensor bias or slow drift, the neural network makes a confident, completely unphysical prediction. 

### The Core Solution: Dual Independent Judges

> **Final design (Section 0).** On real data the two judges took a different form: M1 is a small physics twin fitted to each cell's own recent trusted cycles (not one frozen laboratory model), and M2 estimates SOH from partial capacity curves. Attacks are detected from the twin's voltage residual (Section 0.3) rather than from the M1–M2 divergence drawn below.
This framework introduces an asymmetric, dual-judge verification architecture:
* **Judge #1: Model M1 (Physics & Chemistry Trust Anchor)**: An un-hackable, formula-driven reference model grounded in first-principles electrochemistry (2RC Thévenin Equivalent Circuit, lumped heat budgets, and Arrhenius chemical kinetics). It is calibrated **offline once** on quarantined laboratory data (Tier T) and **frozen**. It has no learned statistical surface to exploit.
* **Judge #2: Model M2 (Data-Driven Sequence Intelligence)**: A high-capacity machine learning engine trained on verified multi-cell fleet data (Tier V) to capture complex, non-linear degradation nuances.

```
       LIVE STREAMING TELEMETRY (CAN Bus / Cloud Telematics)
                 Voltage (V) · Current (I) · Temperature (T)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
    ┌─────────────────────────┐             ┌─────────────────────────┐
    │  MODEL M1: TRUST ANCHOR │             │  MODEL M2: DATA-DRIVEN  │
    │  - 2RC Thevenin ECM     │             │  - Deep Learning / SSM  │
    │  - Lumped Heat Equation │             │  - High-capacity pattern│
    │  - Arrhenius Kinetics   │             │    recognition          │
    │  - Frozen parameters    │             │  - Offline verified     │
    └────────────┬────────────┘             └────────────┬────────────┘
                 │ Prediction r_A                        │ Prediction r_B
                 └───────────────────┬───────────────────┘
                                     ▼
                    ┌─────────────────────────────────┐
                    │      THE CORE SECURITY SIGNAL   │
                    │      Residual Divergence Δr     │
                    │         Δr = |r_A - r_B|        │
                    └────────────────┬────────────────┘
                                     │
                  ┌──────────────────┴──────────────────┐
                  ▼                                     ▼
      Δr ≈ 0 (Consensus)                     Δr >> 0 (Disagreement)
      True Physical Aging                    Cyberattack or Sensor Fault
      Update Fleet Health                    Trigger M4 Provenance Isolation
```

**The Definitive Security Invariant**: If telemetry is manipulated by an adversary, the data-driven model (M2) may be fooled, but the physical laws of conservation of charge, conservation of energy, and monotonic impedance growth (M1) **cannot be hacked**. When M1 and M2 disagree, the system detects cyber-physical tampering with mathematical certainty.

---

## 3. End-to-End System Architecture (The 8-Stage Pipeline)

> The eight stages are unchanged; Stages 3–8 are realised on real data by Notebooks 12–16 (Section 0.1).

The framework is organized as a sequential 8-stage pipeline where data transitions through strict physical, programmatic (trust-tier), and algorithmic gates:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                       8-STAGE PIPELINE BLUEPRINT                                       │
├───────────────┬──────────────────────────────────────────┬─────────────────────────────────────────────┤
│ STAGE         │ MODULE / ROLE                            │ KEY ARTIFACTS / ENFORCEMENT                 │
├───────────────┼──────────────────────────────────────────┼─────────────────────────────────────────────┤
│ 1. Ingestion  │ Canonical Telemetry Standardization      │ 44 GB Parquet, SI units (V, A, °C, s, Ah)   │
│ 2. Quarantine │ Trust-Tier Gating & Isolation            │ Tier T, F, V, C, X (PermissionError guards) │
│ 3. M1 Physics │ Calibrated Offline Trust Anchor          │ m1_calibrated_parameters.json, 4-Oracle vec │
│ 4. M2 AI      │ Sequence & State-Space Modeling          │ PyTorch Streaming Dataset, TCN, Mamba SSM   │
│ 5. M3 Fusion  │ Residual & Physics-Informed Fusion       │ Residual r_B = y - y_M1 (Zero-leakage)      │
│ 6. M4 XAI     │ Dual-Lens Explainability & Provenance    │ TreeSHAP + Attention Rollout + Consistency  │
│ 7. M5 Diagn.  │ Multi-Head Attack / Fault Attribution    │ 11-class classification matrix              │
│ 8. M6 Healing │ Physics-Constrained State Reconstruction │ Reconstructed V_true, SOH_corrected         │
└───────────────┴──────────────────────────────────────────┴─────────────────────────────────────────────┘
```

1. **Stage 1: Unified Ingestion (`battery_loader`)**: Standardizes 17 disparate battery datasets from global research institutions into unified, high-performance Parquet schemas with canonical SI units.
2. **Stage 2: Trust-Tier Quarantine**: Programmatically prevents training data poisoning: every frame carries its trust tier, and the attack simulator refuses Tier T data (`assert_attackable` raises `PermissionError`). Ensures calibration datasets are quarantined from adversarial simulations.
3. **Stage 3: Model M1 (Physics & Chemistry Anchor)**: Fits 7th-order $OCV(SOC)$ polynomials, dynamic impedance ($R_0, R_1, C_1, R_2, C_2$), thermal mass ($mc, hA$), and Arrhenius activation energy ($E_a$). Implements the 4-check Physical Consistency Oracle.
4. **Stage 4: Model M2 (Data-Driven Sequence Model)**: Multi-model tournament evaluated under strict anti-leakage splitting (split strictly by physical cell, preserving Farasis pack modules and SDU life phases).
5. **Stage 5: Model M3 (Fusion Engine)**: Combines M1 and M2. Uses **Residual Fusion** as the primary strategy: M1 predicts the baseline physical trajectory, and M2 is trained strictly on what M1 leaves behind ($r_A = y - \hat{y}_{M1}$). The physics term is never learned from the live attackable stream.
6. **Stage 6: Model M4 (Provenance & Explainability XAI)**: The core arbiter that answers: *"Is this battery aged or hacked?"* Combines statistical attribution (which input channels moved the prediction) with the physical consistency vector ($e_{charge}, e_{energy}, v_{thermal}, v_{monotonic}$).
7. **Stage 7: Model M5 (Diagnostic Attribution)**: Classifies the specific anomaly family (e.g., distinguishing a linear voltage ramp attack from genuine internal resistance growth).
8. **Stage 8: Model M6 (Self-Healing State Reconstruction)**: Reconstructs uncorrupted ground-truth telemetry using M1's inverse electrochemical equations, allowing the vehicle to limp safely to a service facility.

---

## 4. The Two Independent Judges Principle (M1 vs. M2)

To understand why this architecture is built this way, consider how the two judges interact during real-world operations:

### The Two Judges in Plain Words

| Dimension | Judge #1: Model M1 (Physics-Chemistry) | Judge #2: Model M2 (Data-Driven AI) |
|---|---|---|
| **Underlying Math** | Differential equations, Kirchhoff's laws, Arrhenius kinetics | Neural sequence models, State-Space equations, GBDTs |
| **How It Learns** | Calibrated once offline in a controlled lab | Discovers patterns from thousands of cycling hours |
| **Adaptability** | Completely frozen. Never adapts to live data | High. Can capture subtle, multi-variable interactions |
| **Blind Spots** | Simplified assumptions (e.g., lumped 2RC approximations) | Vulnerable to adversarial spoofing, drift, and OOD data |
| **Hackability** | **Mathematically impossible to manipulate via CAN bus** | **Vulnerable if relying solely on statistical patterns** |

### The Non-Negotiable Retraining Rule
**Model M1 and Model M2 must never be retrained on live, unverified field data.** 
If an AI model continuously updates its weights from live vehicle streams, an attacker can execute a "slow-boil" attack: injecting micro-biases over months that gradually retrain the model to accept dangerous degradation as normal. Retraining occurs strictly offline, on verified forensic dumps, with human sign-off.

> **How the final twin relates to this rule.** The per-cell twin (Section 0.3) is refitted from the cell's own two previous cycles, which are assumed trusted. That is what lets it follow genuine ageing (Tier C false alarms 0–1.4 %), but an attack already present in those cycles would be absorbed into the twin. Anchoring the twin to an earlier verified window, and testing slow poisoning across cycles, is listed in [`future_scope.md`](future_scope.md) (item 4).

---

## 5. Universal Dataset Corpus & Strict Trust Tiers

The framework unifies **17 experimental dataset views** comprising **44 GB of compressed Parquet data** (converted from 131 GB of raw laboratory formats across CSV, MAT, and pickle files). 

```
                               44 GB UNIFIED BATTERY CORPUS
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│ TIER T: Quarantined Physics Calibration (76 Cells)                                          │
│ CALCE_OCV · Oxford · CALB · NASA_AGING · RWTH_EIS                                           │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ TIER V: Held-Out Validation for M2 & M3 Tournament (294 Cells)                              │
│ Stanford/MIT (140 cells) · HUST (77 cells) · XJTU (42 cells) · Tongji · ISU · Farasis (pack)│
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ TIER C: Genuine Degradation Negative Control (Zero Attacks)                                 │
│ SDU (Second-life) · RWTH · SNL_LFP · UL_Purdue                                              │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ TIER F: Attack Simulation Substrate (Adversarial Targets)                                   │
│ CALCE_DYNAMIC · NASA_RANDOM · XJTU Batch-5                                                  │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ TIER X: Beyond-Li-Ion Chemistry Transfer Benchmarks                                         │
│ NAion (Sodium-ion) · ZNion (Zinc-ion aqueous)                                               │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### The Trust Tiers Enforced in Code
To eliminate academic cheating and data leakage, datasets are quarantined at the code level:

```python
from battery_loader import DataSource, assert_attackable, list_cells, load_cell

src = DataSource.auto()
df = load_cell(src, list_cells(src, "CALCE_OCV")[0])   # frame carries trust_tier "T" in df.attrs

# Enforces the trust-tier quarantine:
assert_attackable(df)  # RAISES PermissionError! Tier T cannot be corrupted.
```

### Complete Dataset Roster

| Dataset | Chemistry | Form Factor | Cells | Raw Size | Role & Trust Tier | Capabilities & Notes |
|---|---|---|---|---|---|---|
| **CALCE_OCV** | NMC | Pouch | 4 | 0.8 GB | **Tier T** (Calibration) | Incremental OCV pulses at 0.05C, ideal for $OCV(SOC)$ polynomial fitting. |
| **Oxford** | Co-oxide | Pouch | 8 | 1.8 GB | **Tier T** (Calibration) | Characterized dynamic impedance and thermal convection transients. |
| **CALB** | LFP | Prismatic | 5 | 0.5 GB | **Tier T** (Calibration) | 5 ambient temperatures ($-10^\circ\text{C}$ to $45^\circ\text{C}$) for Arrhenius $E_a$ calibration. |
| **NASA_AGING** | LCO | 18650 | 34 | 1.2 GB | **Tier T** (Calibration) | Baseline reference degradation curves under thermal stress. |
| **RWTH_EIS** | NMC | Cylindrical | 12 | 2.1 GB | **Tier T** (Calibration) | Full impedance spectroscopy (EIS) reference curves. |
| **Stanford/MIT** | LFP | A123 18650 | 140 | 6.7 GB | **Tier V** (Validation) | The primary M2 tournament corpus; fast-charging policies (up to 8C). |
| **HUST** | LFP | A123 18650 | 77 | 4.2 GB | **Tier V** (Validation) | High-cycle multi-stage degradation across identical chemistry. |
| **XJTU** | LFP | 18650 | 42 | 2.9 GB | **Tier V** (Validation) | Dynamic urban driving schedules; converted `relative_time_min` to `time_s`. |
| **Tongji** | NMC | Pouch | 10 | 1.1 GB | **Tier V** (Validation) | Real-world EV drive cycles with aggressive regenerative braking pulses. |
| **Farasis** | NMC | Pouch Module | 15 | 8.4 GB | **Tier V** (Validation) | Multi-cell packs with thermal cross-talk. Evaluated with pack-group isolation. |
| **ISU_ILCC** | NMC | 18650 | 6 | 0.6 GB | **Tier V** (Validation) | Low-current baseline validation. |
| **SDU** | LFP | 26650 | 20 | 5.2 GB | **Tier C** (Negative Control)| 1st-life EV retirement transitioning into 2nd-life grid storage. Zero attacks. |
| **RWTH** | NMC | Cylindrical | 18 | 3.4 GB | **Tier C** (Negative Control)| Long-term aging across diverse depths of discharge (DOD). |
| **SNL_LFP** | LFP | 18650 | 15 | 2.8 GB | **Tier C** (Negative Control)| Sandia National Lab multi-temperature aging matrix. |
| **UL_Purdue** | LFP | 18650 | 8 | 1.1 GB | **Tier C** (Negative Control)| Extended cycle degradation to 50% SOH. |
| **CALCE_DYNAMIC**| NMC | Pouch | 6 | 0.9 GB | **Tier F** (Attack Substrate)| Dynamic US06, DST, and FUDS driving schedules. |
| **NASA_RANDOM** | LCO | 18650 | 4 | 0.4 GB | **Tier F** (Attack Substrate)| Randomized current walk sequences, ideal for stealth spoofing attacks. |
| **NAion / ZNion**| Non-Li | Diverse | 8 | 0.4 GB | **Tier X** (Transfer) | Sodium-ion and Zinc-ion chemistries for zero-shot generalization testing. |

---

## 6. Tier F Attack & Sensor Fault Simulator

The framework contains a built-in attack simulator (`battery_loader.attacks`) that implements **11 malicious cyberattack and sensor fault families**.

```
                           RAW TELEMETRY WINDOW (512 SAMPLES)
                 Voltage (V) · Current (I) · Temperature (T) · Time (s)
                                           │
                                           ▼
                 ┌───────────────────────────────────────────────────┐
                 │          TIER F ATTACK INJECTION ENGINE           │
                 │ - Dimensionless magnitude sweep (0.5σ to 5.0σ)    │
                 │ - Physical unit delta logging (mV, mA, °C)        │
                 │ - Paired clean/corrupted serialization            │
                 └─────────────────────────┬─────────────────────────┘
                                           │
                 ┌─────────────────────────┴─────────────────────────┐
                 ▼                                                   ▼
    ┌─────────────────────────────┐                     ┌─────────────────────────────┐
    │     SENSOR FAULT DOMAIN     │                     │     MALICIOUS CYBERATTACKS  │
    │ - Noise (Precision loss)    │                     │ - Bias / Scaling (FDIA)     │
    │ - Drift (Square-root aging) │                     │ - Replay (Historic pasting) │
    │ - Dropout (Channel blank)   │                     │ - Spoof (Unphysical fault)  │
    │ - Stuck-At (Sensor freeze)  │                     │ - Mask (Hiding true damage) │
    └─────────────────────────────┘                     │ - Coordinated (Constant R)  │
                                                        └─────────────────────────────┘
```

### The 11 Attack Families Formulated

1. **Bias Injection (`bias`)**: Constant additive displacement:
   $$x'(t) = x(t) + \mu \cdot \text{IQR}(x)$$
2. **Ramp Attack (`ramp`)**: Linearly growing displacement designed to evade step-change detectors:
   $$x'(t) = x(t) + \mu \cdot \text{IQR}(x) \cdot \left(\frac{t - t_0}{T}\right)$$
3. **Scaling Attack (`scaling`)**: Multiplicative gain error:
   $$x'(t) = \bar{x} + (x(t) - \bar{x}) \cdot (1 + \alpha)$$
4. **Sensor Drift (`drift`)**: Non-linear diffusion-shaped drift:
   $$x'(t) = x(t) + \mu \cdot \text{IQR}(x) \cdot \sqrt{\frac{t - t_0}{T}}$$
5. **Gaussian Noise Injection (`noise`)**: Zero-mean noise degrading sensor SNR:
   $$x'(t) = x(t) + \mathcal{N}(0, \sigma^2)$$
6. **Replay Attack (`replay`)**: Replaces the active window with a historical, healthy window from the same cell recorded 200 cycles earlier.
7. **Spoofed Thermal Runaway (`spoof`)**: Fabricates a critical battery fault (e.g., voltage collapsing by $400\,\text{mV}$ while temperature surges by $15\,^\circ\text{C}$) while current remains completely flat ($I = 0\,\text{A}$).
8. **Masked Fault Attack (`mask`)**: Smooths away real voltage sag or resistance spikes during high discharge, hiding genuine degradation from safety shutoffs.
9. **Sensor Dropout (`dropout`)**: Complete loss of signal; sensor reading drops to zero ($x'(t) = 0$).
10. **Stuck-At Fault (`stuck_at`)**: Sensor ADC locks up and holds the last observed value ($x'(t) = x(t_0)$).
11. **Coordinated Attack (`coordinated`) — *The Strongest Adversary***: Scales voltage and current simultaneously such that dynamic apparent resistance $R_{app} = \frac{\Delta V}{\Delta I}$ remains invariant, evading standard resistance-based thresholding.

### Paired Sample Integrity
Every corrupted sample is saved alongside its exact uncorrupted counterpart under a shared `pair_id`. Ground-truth physical deltas (`delta_voltage_V`, `delta_current_A`, `delta_temperature_C`) are explicitly recorded in `manifest.parquet`, enabling automated scoring for M6 reconstruction.

---

## 7. Feature Factory & Physical Consistency Oracle

The `battery_loader.features` module transforms raw electrical signals into high-order electrochemical state indicators:

### 1. State of Charge ($SOC$) & Capacity Fade ($SOH$)
* **Coulomb Counting ($SOC$)**:
  $$SOC(t) = SOC(t_0) - \frac{1}{C_{nominal}} \int_{t_0}^t \eta(I) \cdot I(\tau) \, d\tau$$
* **State of Health ($SOH$)**:
  $$SOH = \frac{Q_{usable}}{Q_{nominal}} \times 100\%$$

### 2. Differential Capacity ($dQ/dV$)
Acts as an internal non-destructive chemical scan. Identifies phase transitions in graphite-NMC/LFP electrodes by filtering and taking the numerical derivative:
$$\frac{dQ}{dV} = \frac{I(t)}{\frac{dV(t)}{dt}}$$

### 3. Dynamic Internal Resistance ($R_{int}$)
Extracted from instantaneous current pulses ($I > 0.5\,\text{C}$) across millisecond intervals:
$$R_{int} = \left| \frac{V(t_k) - V(t_{k-1})}{I(t_k) - I(t_{k-1})} \right|$$

### 4. The 4-Element Physical Consistency Oracle
Evaluates whether incoming telemetry conforms to textbook laws of nature. Produces the consistency vector $\mathbf{v}_{oracle} = [e_{charge}, e_{energy}, v_{thermal}, v_{monotonic}]$:
1. **$e_{charge}$ (Conservation of Charge)**: Ampere-hour throughput must match the integrated current within cell coulombic efficiency bounds ($|\Delta Q - \int I dt| < \epsilon_Q$).
2. **$e_{energy}$ (Conservation of Energy / Joule Heating)**: Heat dissipated plus electrical work must balance thermodynamic potential change ($E_{in} - E_{out} = \Delta U_{stored} + Q_{dissipated}$).
3. **$v_{thermal}$ (Thermal Rate of Diffusion)**: The battery temperature cannot jump faster than thermal mass allows ($\frac{dT}{dt} \le \frac{I^2 R + hA(T - T_{amb})}{mc}$).
4. **$v_{monotonic}$ (Monotonic Degradation)**: True electrochemical capacity cannot spontaneously increase without a recharge cycle.

---

## 8. Model M1: Physics & Chemistry Trust Anchor Calibration

> This is the first M1, a laboratory model calibrated once and frozen. On real cells the final M1 is a physics twin fitted to each cell's own recent cycles ([Section 0.3](#0-real-data-framework-final-results)); the calibration and the consistency oracle below are kept because they shaped that design.

Model M1 is calibrated offline in [`notebooks/03_m1_physics_calibration.ipynb`](notebooks/03_m1_physics_calibration.ipynb) using 76 quarantined cells from Tier T (`CALCE_OCV`, `Oxford`, `CALB`, `NASA_AGING`).

```
                    TIER T QUARANTINED BENCHMARK DATASETS
          CALCE (OCV Pulses) · Oxford (Thermal Transients) · CALB (Temp Range)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
    ┌─────────────────────────┐             ┌─────────────────────────┐
    │  M1a: 2RC THEVENIN ECM  │             │  M1b: LUMPED HEAT MODEL │
    │ 7th-order OCV(SOC) poly │             │ Thermal mass: mc = 48.2 │
    │ R0 = 0.0125 Ω           │             │ Convection:   hA = 0.145│
    │ R1 = 0.0084 Ω, C1 = 184F│             │ Validated on transients │
    │ R2 = 0.0152 Ω, C2 = 942F│             └────────────┬────────────┘
    └────────────┬────────────┘                          │
                 │                                       │
                 └───────────────────┬───────────────────┘
                                     ▼
                    ┌─────────────────────────────────┐
                    │     M1c: ARRHENIUS KINETICS     │
                    │   Ea = 31.4 kJ/mol, R^2 > 0.98  │
                    │   Accelerated degradation scale │
                    └────────────────┬────────────────┘
                                     ▼
                    FROZEN CALIBRATION ARTIFACTS
                    m1_calibrated_parameters.json
                    m1_calibration_report.md
```

### Calibrated Physics Equations
* **2RC Equivalent Circuit Model**:
  $$V_{terminal}(t) = OCV(SOC) - I(t)R_0 - V_{RC,1}(t) - V_{RC,2}(t)$$
  $$\frac{dV_{RC,i}}{dt} = -\frac{1}{R_i C_i} V_{RC,i}(t) + \frac{1}{C_i} I(t), \quad i \in \{1, 2\}$$
* **Lumped Thermal Differential Equation**:
  $$mc \frac{dT_{cell}}{dt} = I(t)^2 R_{int} + I(t) T_{cell} \frac{d(OCV)}{dT} - hA (T_{cell} - T_{ambient})$$
* **Arrhenius Chemical Aging**:
  $$k_{aging}(T) = A \cdot \exp\left( - \frac{E_a}{R \cdot T} \right)$$
  Activation energy: the saved run of Notebook 03 fits $E_a = 44.04\,\text{kJ/mol}$ from three representative fade rates (25, 35, 45 °C). The diagram above (mc = 48.2 J/K, hA = 0.145 W/K, $E_a$ = 31.4 kJ/mol) shows the NMC parameter set hard-coded in Notebooks 07–09, which differs from the values Notebook 03 exports (mc = 44.8 J/K, hA = 0.82 W/K, $E_a$ = 44.04 kJ/mol). Note that in Notebook 03 the thermal values and the fade rates are entered by hand rather than fitted from the corpus.

---

## 9. Model M2 Phase I: Tabular Bake-Off & The Fatal Shortcomings of GBDTs

> **Superseded.** Notebook 04 trained Random Forest (plus LightGBM / XGBoost when installed) on per-window statistics of the Tier V cells; scaled to all cells on Kaggle it ran out of memory. The final M2 is Notebook 13 ([Section 0.2](#0-real-data-framework-final-results)). Full account: [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md#9-model-m2-phase-i-tabular-bake-off--the-fatal-shortcomings-of-gbdts).

## 10. Model M2 Phase II: Deep Learning & State-Space Models

> **Superseded.** Notebook 05 trained a TCN, a Bi-LSTM with attention and a Mamba state-space model on 512-sample windows. In the final Kaggle run (16 October 2026) the best network reached RMSE 9.89 % (R² 0.17) and a Random Forest on the same windows 8.24 % (R² 0.42). Its fixed cell split (seed 42; 206 / 44 / 44 Tier V cells) is still used by every later notebook. Full account: [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md#10-model-m2-phase-ii-deep-learning--state-space-models).

## 11. Model M3: Hybrid Physics-AI Fusion & Dual-Judge Arbitration

> **Superseded.** Notebooks 06–07 (removed; still in the git history) fused the laboratory-calibrated M1 with a data-driven M2 on synthetic drives. Checked on real windows, the design did not transfer (53 % / 14 % detection at 7 % false alarms), and it was replaced by the per-cell twin ([Section 0.3](#0-real-data-framework-final-results)). Full account: [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md#11-model-m3-hybrid-physics-ai-fusion--dual-judge-arbitration).

## 12. Model M4, M5 & M6: Explainability, Diagnosis & State Reconstruction

> **Superseded.** Notebooks 08–10 (removed; still in the git history) explained, diagnosed and repaired alarms on synthetic data. The final M4/M5 and M6 are Notebooks 15–16 ([Sections 0.4–0.5](#0-real-data-framework-final-results)). Full account: [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md#12-model-m4-m5--m6-explainability-diagnosis--state-reconstruction).

---

## 13. Codebase Architecture & Turnkey Execution

> **Note on Academic Defense & Reviewer Inquiries**:
> For the comprehensive defense guide covering why pure deep learning fails, why Tier C is essential, quarantine protection against poisoning, and anti-leakage splitting, see the dedicated reference document: [Ref Docs/Academic_Defense_Guide.md](Ref%20Docs/Academic_Defense_Guide.md).

### Directory Organization

See the repository tree in [Section 1](#1-repository-structure--sequential-file-execution-guide).

### Turnkey Execution Quickstart

#### 1. Zero-Configuration Loader
```python
from battery_loader import DataSource, list_cells, load_cell

# Auto-detects Kaggle /kaggle/input, local ./Datasets, or Datasets.zip
src = DataSource.auto()

# List and load cells with canonical schema in SI units
cells = list_cells(src, "Stanford")
df = load_cell(src, cells[0])

print(df.columns.tolist())
# ['time_s', 'voltage_V', 'current_A', 'temperature_C', 'capacity_Ah', 'cycle_index']
```

#### 2. Running Tests and Code Checks (199 tests; 108 more need the 44 GB corpus)
```bash
PYTHONPATH=src pytest tests/ -v
ruff check src tests tools scratch                                   # settings in ruff.toml
PYTHONPATH=src coverage run --source=src/battery_loader -m pytest -q tests && coverage report
```
The same checks run on every push (`.github/workflows/checks.yml`). `requirements-lock.txt` records the exact package versions used for the reported local runs.

#### 3. Twin-Based Attack Detection on the Real-Data Bundle
```python
import pandas as pd
from battery_loader.bundle import load_bundle
from battery_loader.detect import evaluate_cell

b = load_bundle("outputs/real_bundle")              # Notebook 12 output
cell = next(c for c in b.manifest["splits"]["test"] if c.startswith("HUST/"))
rows = pd.DataFrame(evaluate_cell(b.streams, cell, attacks={"voltage_bias_mV": (25.0,)}, max_eval_cycles=5))
print(rows.groupby(["attack", "magnitude"])["twin"].median())   # attacked cycles score higher than clean
```

#### 4. Local vs. Cloud/Kaggle Execution Guidelines

The framework is partitioned into two execution domains to maximize reproducibility while avoiding local storage bottlenecks:

| Notebook Pipeline | Environment | Data & Hardware Prerequisites | Runtime |
| :--- | :--- | :--- | :--- |
| **`01_attack_simulation_tier_f.ipynb`** | Cloud (Kaggle) | 44+ GB raw corpus (`Datasets/CALCE`, `NASA`), Kaggle Secrets | ~15 min |
| **`02_features_and_tier_c_corpus.ipynb`** | Cloud (Kaggle) | 44+ GB raw corpus (`Datasets/SDU`, `RWTH`, `SNL`) | ~25 min |
| **`03_m1_physics_calibration.ipynb`** | Cloud (Kaggle) | Quarantined Tier T laboratory sets (`CALCE`, `Oxford`) | ~10 min |
| **`04_m2_baseline_bakeoff.ipynb`** | Cloud (Kaggle) | Extracted cycle features across 250 validation cells | ~20 min |
| **`05_m2_deep_learning_ssm.ipynb`** | Cloud (Kaggle GPU) | CUDA GPU (T4/P100), PyTorch Mamba SSM streaming | ~45 min |
| **`12_real_data_bundle_export.ipynb`** | Cloud (Kaggle CPU) | 44 GB corpus; writes the 205 MB bundle | ~17 min |
| **`13_m2_soh_from_aligned_curves.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | minutes |
| **`14_m3_twin_detection.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | tens of minutes |
| **`15_m4_m5_real_diagnosis.ipynb`** | **Local / Workstation** | `outputs/m3_v2/` from Notebook 14 | minutes |
| **`16_m6_real_repair.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | minutes |
| **`17_robustness_and_runtime.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_v2/`, `outputs/m2_v2/` | about 35 min |
| **`18_paper_figures.ipynb`** | **Local / Workstation** | outputs of Notebooks 13–17 | minutes |
| **`19_detection_without_known_onset.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_v2/` | about 5 min |
| **`20_persistent_attack_and_refit.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_onset/` | minutes |
| **`21_consecutive_cycle_bundle_export.ipynb`** | Cloud (Kaggle CPU) | 44 GB corpus; writes `real_bundle_runs` | about 30 min |
| **`22_twin_near_cutoff.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_onset/` | about 10 min |
| **`23_stronger_baselines.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_onset/` | about 1 h |
| **`24_ekf_absorbs_current_error.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | minutes |
| **`25_trust_aware_soh.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_onset/` | about 10 min |
| **`26_persistent_attack_consecutive_cycles.ipynb`** | **Local / Workstation** | `outputs/real_bundle_runs/`, `outputs/m3_onset/` | about 1 min |
| **`27_cross_cell_consistency.ipynb`** | **Local / Workstation** | both bundles, `outputs/m3_v2/` | about 12 min |
| **`28_adaptive_attackers.ipynb`** | **Local / Workstation** | both bundles, `outputs/m3_onset/`, `outputs/m3_baselines/` | about 3 min |
| **`29_more_cycles_and_drive_profile.ipynb`** | **Local / Workstation** | `outputs/real_bundle_runs/` | about 2 h |
| **`30_poisoned_imputer.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | hours (CPU) |
| **`31_tier_c_drift.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_onset/` | about 5 min |
| **`32_unknown_attack_family.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | about 1 h |
| **`33_soh_explanation.ipynb`**, **`34_few_shot_transfer.ipynb`**, **`37_soh_on_random_walk_cells.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` (37 also the runs bundle) | minutes to 12 h |
| **`35_detection_delay.ipynb`**, **`36_temperature_resistance.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | minutes |

##### Running Local Notebooks:
After downloading the Notebook 12 output into `outputs/real_bundle/`:
```bash
export PYTHONPATH=src
export MPLCONFIGDIR=/tmp/matplotlib
pytest tests/
for nb in 13_m2_soh_from_aligned_curves 14_m3_twin_detection 15_m4_m5_real_diagnosis 16_m6_real_repair \
          17_robustness_and_runtime; do
  jupyter nbconvert --to notebook --execute --output /tmp/$nb.ipynb notebooks/$nb.ipynb
done
python3 scratch/build_notebook_guide.py   # rebuilds the PDF guide
```
Notebooks 18–40 are generated by `tools/build_notebook_NN.py` and executed in place (Notebook 26 also needs `outputs/real_bundle_runs/` from the Notebook 21 Kaggle run):
```bash
python3 tools/build_notebook_25.py
(cd notebooks && jupyter-execute --inplace --timeout=-1 25_trust_aware_soh.ipynb)
```
The paper is rebuilt from the outputs with:
```bash
python3 paper/export_figures.py && (cd paper && tectonic main.tex)
```

---

## 14. Project Chronology & Milestone Log

### Weeks 16–17 · 25 October – 4 November 2026: Research Paper and Faculty Review
* Research paper drafts 1–6 (Drafts 5 and 6 kept in `Ref Docs/Research Paper Drafts/`), then a LaTeX (IEEEtran) rebuild in `paper/` after the faculty review of Draft 6 (27 comments; hidden text in the old figure files removed).
* Notebooks 19–26 for the review: detection without a known onset, persistent attacks and refit strategies on stored and on consecutive cycles (consecutive-cycle bundle from Kaggle, Notebook 21), twin options near the cut-off voltages, stronger baselines (tuned EKF, bias EKF, SoC check, isolation forest), a proposition and check of why the EKF absorbs current errors, and trust-aware SOH. Results in Section 0.7. The SoC check and a tuned EKF turned out stronger than the default EKF baseline, and the paper now says so.
* Removed the superseded synthetic study (old Notebooks 04 local and 06–11; still in git history). Open faculty comments are in `Ref Docs/Faculty_Comments_Work_Plan.md`.
* **Tests:** 199 passed, 108 skipped.

### Week 15 · 24 October 2026: Robustness and Runtime (Notebook 17)
* Confidence intervals for detection, multi-cycle detection and M4/M5; the twin's AUC exceeds the EKF's on every HUST attack with the paired 95 % interval above zero.
* Five-fold cross-validation over all Tier V cells and leave-one-protocol-group-out: HUST generalises to unseen protocols, XJTU does not (SOH 3.6–8.4 % on a held-out protocol).
* Runtime per cycle: all stages under 0.1 s on a laptop CPU; the twin is about five times faster than the EKF baseline. Results in Section 0.6.

### Week 15 · 22–23 October 2026: Quality Pass
* Software quality checklist (`Software_Quality_Checklist.pdf`): AI-generated draft, evaluated against measured evidence, then fixed (10 → 20 of 22 items pass).
* 18 tests for the twin, detection and SOH-curve modules (coverage 66 → 77 %); pyflakes findings 46 → 0; `ruff.toml`; complete `requirements.txt` and `requirements-lock.txt`; GitHub Actions CI; README claims corrected.
* README shortened from 1,631 to about 640 lines; superseded material moved to [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md).

### Week 14 · 17 October 2026: Documentation Consolidation
* Moved the synthetic study (Notebooks 06–11) to `notebooks/redundant/`; the active pipeline is Notebooks 01–05 and 12–16.
* Replaced `improvements.md` with [`future_scope.md`](future_scope.md), which keeps only items that can be done with the available data, each with an effort estimate; the two data-bound limitations (no clock in Stanford/Farasis, no pack recordings) are stated in Section 15.
* Rebuilt `EV_Battery_Framework_Notebook_Guide.pdf` for the real-data pipeline; updated this README and `Ref Docs/Academic_Defense_Guide.md`.

### Week 14 · 16–17 October 2026: Redesign on Real Data (Notebooks 12–16)
* Checked the synthetic M3–M6 design on real windows: it did not transfer (M3 53 % / 14 % detection at 7 % false alarms; M6 lost to interpolation). Rebuilt the framework on real data; final results are in Section 0.
* **Notebook 12 (Kaggle):** real-data bundle of 353 cells / 524,504 cycles (aligned Q(V) curves, selected full-resolution cycles, audit). Fixes found on the way: Stanford's voltage-sorted discharge data and missing clock, XJTU's per-step clock resets, Farasis charge pulses splitting cycles.
* **Notebooks 13–16:** M2 from partial aligned curves (test R² 0.96–0.97 on Stanford, HUST, XJTU); per-cell physics twin and residual detection (HUST AUC 0.84–1.00 across attacks, Tier C false alarms 0–1.4 %); M4/M5 with cell-grouped CV (M4 AUC 0.92 at 2.3 % false alarms; M5 97 % on alarms); M6 ≈5× better than interpolation on 15–30 min gaps. Open items are listed in `future_scope.md`.
* **Strengthening pass (17 Oct):** full-discharge label rule (XJTU test RMSE 1.15 → 0.71 %, Farasis 7.93 → 3.14 %), ICA baseline and 5 seeds for M2; multi-cycle CUSUM detection (HUST: 5 % current gain 38 → 84 %, 25 mV bias 33 → 79 % at ~1 % false alarms); learned physical rules for the two-view check (29.5 → 92.9 % agreement).
* **Tests:** 164 passed, 108 skipped.

### Earlier milestones (20 July – 15 October 2026)

Dataset acquisition and conversion, the loader and trust tiers, the attack simulator, features, M1 calibration, the Notebook 04–05 M2 work and the synthetic M3–M6 study are logged week by week in [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md#project-chronology-up-to-15-october-2026).

---

## 15. Future Scope

The open items that can be carried out with the available data (the XJTU twin, cross-dataset generalisation, Farasis, adaptive attackers, cross-cell consistency, detection delay, a wider literature comparison) are listed with their measured gap, cause, next step and effort in:

👉 **[`future_scope.md`](future_scope.md)**

The faculty comments on the research paper that are still open, with step-by-step instructions, are in [`Ref Docs/Faculty_Comments_Work_Plan.md`](Ref%20Docs/Faculty_Comments_Work_Plan.md).

Two limitations need data that is not available and are stated as boundaries of this work: Stanford and Farasis have no usable clock (so detection, diagnosis and repair are measured on HUST and XJTU only), and every dataset records single cells, so pack-level checks are validated only in simulation.
