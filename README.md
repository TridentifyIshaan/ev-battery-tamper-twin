# EV-Battery-Framework: Secure & Explainable Predictive Intelligence for Electric Vehicles

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 182 Passed](https://img.shields.io/badge/tests-182%20passed-brightgreen.svg)]()
[![Corpus: 44GB Parquet](https://img.shields.io/badge/corpus-44GB%20Parquet-orange.svg)]()

> **A Unified Framework Combining Physics-Chemistry Trust Anchors, State-Space Sequence AI, and Adversarial Resilience for Mission-Critical Battery Management Systems (BMS).**

> **Start here: [Section 0, the real-data framework](#0-real-data-framework-final-results)** (Notebooks 12–16) holds the final method and every reported result, measured on held-out real cells. Sections 2–14 describe how the project developed, including an earlier synthetic study (Notebooks 06–11, now in `notebooks/redundant/`) whose numbers are superseded; superseded sections carry a note at their top. [`EV_Battery_Framework_Notebook_Guide.pdf`](EV_Battery_Framework_Notebook_Guide.pdf) is a plain-language walkthrough of every active notebook (01–05 and 12–16), and [`future_scope.md`](future_scope.md) lists the open items.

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

At the 1 %-false-alarm threshold the combined detector (twin OR voltage limits) catches 88 % of 10 % current-gain attacks and 82 % of 50 mV biases on HUST within a single cycle, but 22–26 % of 25 mV biases and 5 % gain errors.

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

Clean test false alarms (combined detector): HUST 1.0 %, XJTU 5.4 %. **False alarms on genuine ageing** (Tier C: SDU, SNL_LFP, UL_Purdue, RWTH): 0–1.4 %. On **XJTU** the twin is near chance for small attacks (its end-of-discharge knee and constant-voltage phase are not captured by the linear twin); only the voltage-limit check detects biases of 25 mV and more (AUC 0.89–0.96).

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
9. [Model M2 Phase I: Tabular Bake-Off & The Fatal Shortcomings of GBDTs](#9-model-m2-phase-i-tabular-bake-off--the-fatal-shortcomings-of-gbdts)
10. [Model M2 Phase II: Deep Learning & State-Space Models](#10-model-m2-phase-ii-deep-learning--state-space-models)
    * [Architectural Foundations & Innovation Pillars](#architectural-foundations--innovation-pillars)
    * [High-Performance Analytical Autograd Kernel (SelectiveScanFn)](#high-performance-analytical-autograd-kernel-selectivescanfn--cpu-vectorized-convolutions)
    * [Step-by-Step Notebook Walkthrough (05_m2_deep_learning_ssm.ipynb)](#step-by-step-notebook-walkthrough-05_m2_deep_learning_ssmipynb)
    * [Final Kaggle Run (Version 6, 16 October 2026)](#final-kaggle-run-version-6-16-october-2026)
11. [Model M3: Hybrid Physics-AI Fusion & Dual-Judge Arbitration](#11-model-m3-hybrid-physics-ai-fusion--dual-judge-arbitration)
    * [Core Mathematical Formulations of Model M3](#core-mathematical-formulations-of-model-m3)
    * [Forensic Autopsy & Mistake Log: Resolving Kaggle Run #3](#forensic-autopsy--mistake-log-resolving-kaggle-run-3-100-fpr-diagnostic--root-cause-elimination)
    * [Tier 1 Advancements: Soft Bayesian Blending, Temporal CUSUM & Adaptive Envelopes](#tier-1-production-advancements-continuous-soft-bayesian-blending-multi-window-temporal-cusum--chemistry-adaptive-envelopes)
12. [Model M4, M5 & M6: Explainability, Diagnosis & State Reconstruction](#12-model-m4-m5--m6-explainability-diagnosis--state-reconstruction)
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
│   ├── build_notebook_12.py … _16.py        # Generate Notebooks 12–16 (nbformat)
│   └── build_notebook_11.py                 # Generates the redundant synthetic Notebook 11
├── scratch/build_notebook_guide.py          # Builds EV_Battery_Framework_Notebook_Guide.pdf (Chrome + pypdf)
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
│   ├── detect.py                            # Real data: M3 detection, baselines, multi-cycle CUSUM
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
│   └── redundant/                           # Superseded: 04 local, 06-11 synthetic study
├── tests/                                   # Step 10: Automated Verification (182 passing tests)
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
│   ├── m2_phase2/                           # Notebook 05: deep-model checkpoints & evaluation report
│   └── m3_advanced_fusion/, m4_explainable_ai/, m5_diagnosis/, m6_repair/, p1_pack_lfp/   # Redundant synthetic study
├── Ref Docs/                                # Research Foundation & Academic Defense
│   └── Academic_Defense_Guide.md            # Comprehensive defense guide & reviewer FAQ
├── EV_Battery_Framework_Notebook_Guide.pdf  # Plain-language walkthrough of Notebooks 01–05 and 12–16
├── future_scope.md                          # Open items doable with the available data (gap, cause, next step, effort)
└── README.md                                # Complete unified project master documentation
```

### Complete File-by-File Explanation in Sequence of Usage

To reproduce, extend, or run the framework, modules must be executed in the following sequential order:

![Repository Architecture](diagrams/Architecture/repo_architecture.svg)

#### Phase 0: Environment Setup & Raw Ingestion Tools
1. **`requirements.txt`**: Declares required Python libraries (`torch>=2.2.0`, `pyarrow>=15.0.0`, `scipy>=1.12.0`, `pandas>=2.0.0`, `scikit-learn>=1.4.0`, `pytest>=8.0.0`, etc.). Must be installed first via `pip install -r requirements.txt`.
2. **`tools/ingest_batteryarchive.py`**: Raw ingestion utility that unzips external Battery Archive CSV archives and converts them into the standardized Parquet directory layout (`Datasets/BatteryArchive/<Source>/<cell>/timeseries.parquet`), preserving original column headers for downstream mapping.
3. **`tools/check_duplicates.py`**: Corpus verification tool. Executes structural lookups and statistical fingerprinting across all 17 datasets to verify that identical physical cells never leak across train/test splits and that quarantined Tier T calibration cells remain strictly isolated.

#### Phase 1: Canonical Data Ingestion & Quarantine Core (`src/battery_loader/`)
4. **`src/battery_loader/schema.py`**: Foundational schema definitions: `CellRef`, `TrustTier` (CALIBRATION `T`, FIELD `F`, VALIDATION `V`, CONTROL `C`, TRANSFER `X`), `Capabilities`, and the 6 canonical columns (`time_s`, `voltage_V`, `current_A`, `temperature_C`, `capacity_Ah`, `cycle_index`) in SI units.
5. **`src/battery_loader/registry.py`**: Central registry of 17 dataset specifications (`DatasetSpec`). Defines source-to-canonical column renamings, raw unit multipliers (e.g. $\text{mA} \to \text{A}$, $\text{min} \to \text{s}$), file path globs, regex extractors, and trust tier assignments.
6. **`src/battery_loader/sources.py`**: Dynamic discovery engine (`DataSource.auto()`). Automatically detects dataset locations across local folders (`./Datasets`), compressed archives (`Datasets.zip`), and cloud paths (`/kaggle/input/...`) with zero hardcoded paths.
7. **`src/battery_loader/adapters.py`**: Laboratory schema adapters. Translates idiosyncratic lab formats (Oxford multi-segment cycling files, RWTH text unit headers, NASA multi-file discharge splits) into clean canonical DataFrames.
8. **`src/battery_loader/loader.py`**: User-facing high-performance streaming cell loader (`load_cell`, `iter_cells`, `list_cells`). Enforces `assert_attackable` permission barriers ensuring Tier T calibration data cannot be corrupted.
9. **`src/battery_loader/__init__.py`**: Top-level package export module, cleanly exposing the unified public API for all downstream scripts, notebooks, and test runners.

#### Phase 2: Threat Modeling & Adversarial Attack Simulation
10. **`src/battery_loader/attacks.py`**: Cyber-physical attack engine implementing 11 malicious cyberattack and sensor fault families (FDIA drift, bias injection, freeze, packet dropouts, noise bursts, scaling). Enforces dimensionless IQR scaling and strict programmatic quarantine protection on Tier T.
11. **`notebooks/01_attack_simulation_tier_f.ipynb`**: Step 1 of the experimental notebook pipeline. Executes attack sweeps across Tier F dynamic field telemetry (e.g., CALCE DST/FUDS, NASA random-walk) to generate ground-truth adversarial scenarios.

#### Phase 3: Feature Engineering & Negative Control Shield
12. **`src/battery_loader/features.py`**: Feature extraction engine. Extracts domain-specific electrochemical features including Coulomb-counting $SOC$, capacity fade $SOH$, dynamic internal resistance $R_{int}$, energy throughput, and differential capacity analysis ($dQ/dV$).
13. **`notebooks/02_features_and_tier_c_corpus.ipynb`**: Step 2 of the notebook pipeline. Extracts per-cycle electrochemical features and curates the Tier C Control corpus (SDU, RWTH, SNL) representing real-world physical aging without cyberattacks to establish false-positive baselines.

#### Phase 4: Model M1 — Physics & Chemistry Trust Anchor
14. **`src/battery_loader/physics_m1.py`**: Electrochemical trust anchor. Implements the 2RC Thévenin Equivalent Circuit Model (ECM), lumped thermal heat budget equation, Arrhenius degradation kinetics, and the 4-check Physical Consistency Oracle ($\Delta SOC$, $R_0$, Arrhenius boundary, thermal dissipation) with multi-chemistry parameterizations (NMC and LFP).
15. **`notebooks/03_m1_physics_calibration.ipynb`**: Step 3 of the notebook pipeline. Calibrates M1 offline once using pure Tier T laboratory data (CALCE incremental OCV, CALB multi-temperature, Oxford). Freezes the parameters as the unhackable ground truth.

#### Phase 5: Model M2 & Model M3 — Sequence AI & Hybrid Physics-AI Fusion
16. **`src/battery_loader/models_m2.py`**: ML infrastructure module. Enforces strict cell-level anti-leakage splitting (`make_cell_splits`), extracts baseline tabular features, and computes standard regression metrics (RMSE, MAE, Max Error).
17. **`notebooks/04_m2_baseline_bakeoff.ipynb`**: Step 4 (Cloud/Kaggle): Executes tabular baselines (Random Forest, plus LightGBM / XGBoost when installed), empirically proving the 16 GB RAM ceiling crash and the vulnerability of tabular trees to stealth adversarial drift.
18. **`notebooks/redundant/04_m2_baseline_bakeoff_local.ipynb`**: Step 4 (Local): Lightweight local execution variant of the tabular bake-off configured for Mac/workstation environments.
19. **`src/battery_loader/sequence_dataset.py`**: High-performance PyTorch streaming engine (`TelemetryWindowDataset`, `StreamingTelemetryDataset`, `ChannelNormalizer`). Uses zero-copy sliding windows to stream raw time-series directly into neural networks across the 294 Tier V cells. The Kaggle run peaked at ~3.2 GB host RSS during window extraction (~4.2 GB during training) — well below the 16 GB ceiling that killed the tabular Phase I run, but not the < 500 MB originally targeted.
20. **`src/battery_loader/sequence_models.py`**: PyTorch deep learning architectures: Dilated 1D Temporal Convolutional Networks (TCN), Bidirectional LSTM with Self-Attention, and pure PyTorch Mamba State-Space Models (SSM) featuring custom analytical autograd kernel `SelectiveScanFn` and vectorized CPU depthwise convolutions, coupled with `DenseRegressionHead` for heteroscedastic uncertainty estimation (`GaussianNLLLoss`).
21. **`src/battery_loader/training_m2.py`**: Production training engine (`M2Trainer`) equipped with Cosine Annealing with Warm Restarts, gradient clipping, early stopping, and live memory profiling.
22. **`notebooks/05_m2_deep_learning_ssm.ipynb`**: *(Superseded by Notebook 13; still defines the fixed cell split.)* Step 5 of the notebook pipeline. Turnkey deep learning tournament training TCN, Bi-LSTM, and Mamba SSM on multi-cell sequence streams with GPU acceleration.
23. **`src/battery_loader/fusion_m3.py`**: *(Superseded synthetic study; see Phase 9.)* Stage 5 Hybrid Physics-AI Fusion engine (`M3HybridFusion`). Implements dual-judge residual arbitration ($\hat{y}_{M3} = \hat{y}_{M1} + \hat{r}_B$), real-time discrepancy detection ($\Delta y = |\hat{y}_{M2} - \hat{y}_{M1}|$), Continuous Soft Bayesian Blending, Multi-Window Temporal CUSUM Detector (`CUSUMDetector`), Physical Consistency Oracle integration, and `PINNLoss`.
24. **`notebooks/redundant/06_m3_hybrid_fusion.ipynb`**: *(Superseded synthetic study; see Phase 9.)* Step 6a of the notebook pipeline. Turnkey Stage 5 Baseline Hybrid Fusion & Arbitration notebook evaluating clean Tier C genuine aging vs. macro Tier F adversarial attacks.
25. **`notebooks/redundant/07_m3_advanced_fusion.ipynb`**: *(Superseded synthetic study; see Phase 9.)* Step 6b of the notebook pipeline. Advanced Stage 5 M3 Tournament benchmarking Continuous Soft Bayesian Blending, Multi-Window Temporal CUSUM against stealth micro-attacks (+15mV bias, slow drift), and multi-chemistry OCV validation (NMC vs. LFP).

#### Phase 6: Explainability, Diagnosis & State Reconstruction
26. **`notebooks/redundant/08_level_E_explainable_AI.ipynb`**: *(Superseded synthetic study; see Phase 9.)* Step 7 of the notebook pipeline. Dual-lens Explainable AI (XAI) combining statistical attribution (attention rollout & SHAP) with physical consistency validation against nature.
27. **`src/battery_loader/diagnosis_m5.py`**: *(Superseded synthetic study; see Phase 9.)* Stage 7 Model M5 Diagnostic Classifier engine. Implements multi-class fault family classification, subsystem origin localization (`NORMAL`, `CELL_INTERNAL`, `SENSOR_VOLTAGE`, `SENSOR_CURRENT`, `SENSOR_TEMP`, `CAN_BUS_COMM` — the `FaultOrigin` enum), physical parameter attribution, and the Two-View Agreement consensus engine.
28. **`notebooks/redundant/09_m5_root_cause_diagnosis.ipynb`**: *(Superseded synthetic study; see Phase 9.)* Step 8 of the notebook pipeline. Turnkey execution of Model M5 multi-class classification, cross-validation, physical parameter drift tracking, and automotive service directives.
29. **`src/battery_loader/repair_m6.py`**: *(Superseded synthetic study; see Phase 9.)* Stage 8 Model M6 Physics-Constrained Repair engine. Implements Forward 2RC Thévenin Observer (terminal voltage), Inverse ECM Observer (current), and Lumped Thermal Integrator (temperature) with the permanent Non-Negotiable `is_repaired` audit flag.
30. **`notebooks/redundant/10_m6_physics_constrained_repair.ipynb`**: *(Superseded synthetic study; see Phase 9.)* Step 9 of the notebook pipeline. Turnkey execution of Model M6 self-healing state reconstruction, benchmarking against naive statistical imputation (69% lower voltage error, 74% lower current error under realistic model mismatch), and audit watermark verification.
31. **`Ref Docs/Academic_Defense_Guide.md`**: Academic defense reference and reviewer Q&A manual detailing why pure deep learning is unsafe for safety-critical BMS, mathematical proofs for dual-judge arbitration, and anti-leakage splitting.

#### Phase 7: Automated Verification & Test Suite
32. **`tests/test_loader.py`**: Verifies canonical column schemas, data types, and unit conversions.
33. **`tests/test_batteryarchive.py`**: Validates Battery Archive adapters, dataset registry entries, and metadata integrity.
34. **`tests/test_attacks.py`**: Validates all 11 cyberattack mathematical definitions, IQR scaling, and Tier T quarantine enforcement.
35. **`tests/test_features.py`**: Tests numerical accuracy and stability of SOC, SOH, $R_{int}$, and $dQ/dV$ computations.
36. **`tests/test_physics_m1.py`**: Verifies 2RC ECM voltage equations, lumped thermal dissipation, and Arrhenius kinetics.
37. **`tests/test_models_m2.py`**: Verifies leak-free cell-level splitting and tabular metric computation.
38. **`tests/test_deep_learning_m2.py`**: Comprehensive test suite (12 tests) for PyTorch sequence datasets, TCN, Bi-LSTM, Mamba SSM forward/backward passes, analytical `SelectiveScanFn` gradient parity, fast-path convolutions, and loss functions.
39. **`tests/test_fusion_m3.py`**: Comprehensive test suite (9 tests) for Stage 5 Model M3 hybrid fusion, residual arbitration, soft Bayesian blending, multi-window CUSUM drift detection, and chemistry-adaptive OCV envelopes.
40. **`tests/test_diagnosis_m5.py`**: Verification suite (6 tests) for Model M5 root-cause diagnosis, subsystem origin isolation, physical parameter attribution, and Two-View Agreement consistency.
41. **`tests/test_repair_m6.py`**: Verification suite (6 tests) for Model M6 physics-constrained repair (voltage, current, temperature), observer calibration, benchmarking vs. naive interpolation, and the non-negotiable flag.

#### Phase 8: System Architecture & Visual Documentation
42. **`diagrams/Architecture/`**: 12 vector diagrams (SVG) detailing the 8-stage pipeline, repo architecture, M1-M6 subsystems, cloud infrastructure, and attack simulator.
43. **`diagrams/Data Structure/`**: 7 structural diagrams (PNG) detailing corpus taxonomy, trust tiers (T, F, V, C, X), and capability matrices.
44. **`diagrams/Tests/`**: 4 verification diagrams (PNG) illustrating schema normalization, adapter testing, and assertion distributions.
45. **`outputs/`**: Designated destination directory for generated model weights, calibration parameter JSONs, evaluation metrics, parity plots, and forensic markdown reports.

#### Phase 9: Real-Data Framework (final results, Section 0)
46. **`src/battery_loader/bundle.py`** + **`notebooks/12_real_data_bundle_export.ipynb`** (Kaggle): exports per-cycle capacities, voltage-aligned Q(V) curves and full-resolution samples of 25 cycles per cell for 353 cells into `outputs/real_bundle/`; reconstructs missing clocks and audits every cell.
47. **`src/battery_loader/soh_curves.py`** + **`notebooks/13_m2_soh_from_aligned_curves.ipynb`**: M2 — SOH from partial voltage windows (full-discharge labels, validation-selected model, ICA and 1D-CNN baselines, cell-bootstrap CIs, cross-dataset check).
48. **`src/battery_loader/twin.py`**: M1 — per-cell linear equivalent-circuit twin over Coulomb-counted charge, refitted on the cell's two previous regular cycles.
49. **`src/battery_loader/detect.py`** + **`notebooks/14_m3_twin_detection.ipynb`**: M3 — attack injection, twin-residual shift/CUSUM detector, EKF χ², ARX and voltage-limit baselines, multi-cycle CUSUM, Tier C false alarms.
50. **`notebooks/15_m4_m5_real_diagnosis.ipynb`**: M4/M5 — tampered-vs-clean and attack-family/subsystem classifiers with cell-grouped CV, and a depth-3 decision tree as the physical second view.
51. **`notebooks/16_m6_real_repair.ipynb`**: M6 — voltage reconstruction over 1–30 min gaps (interpolation, hold-last, causal and bridged twin).
52. **`tests/test_bundle.py`**: bundle export, time reconstruction, Q(V) curves and cycle segmentation on stand-in cells.
53. **`tests/test_real_pipeline.py`**: the per-cell twin, attack injection and detection scores, multi-cycle CUSUM, full-discharge labels, partial-window features, ICA and CNN baselines, on stand-in cells.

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

> **Superseded.** This section documents the first, tabular M2 attempt (Notebook 04). The final M2 (Notebook 13, SOH RMSE 1.60 %) is in [Section 0.2](#0-real-data-framework-final-results).

In Phase I of Model M2, we executed a baseline tournament comparing **Random Forest**, **LightGBM**, and **XGBoost** on window-aggregated tabular features across the Tier V validation corpus (`Stanford`, `HUST`, `XJTU`).

### The Empirical Scaling Experiment & Crash Log
When scaling the tabular extraction from a 35-cell demo subset to the full **250 validation cells** (206 train + 44 test), the Kaggle execution crashed abruptly:

```text
11.6s   19  Extracting training tabular feature matrix...
133.6s  20  Kernel died while waiting for execute reply.
...
134.1s  66  nbclient.exceptions.DeadKernelError: Kernel died
```

### The Root Cause: Linux OOM Killer
Iteratively loading 206 multi-cycle battery files (hundreds of thousands of rows each) into pandas and extracting tabular windows causes heap fragmentation in Python's memory allocator (`glibc malloc`). At 133 seconds, the process RSS memory exceeded Kaggle's **16.0 GB ceiling**, triggering `SIGKILL` (signal 9).

---

### The 5 Fatal Shortcomings of Tabular GBDT Models

This empirical failure and theoretical evaluation reveal that **tabular tree models are fundamentally inadequate for production battery telemetry**:

#### 1. Information Destruction via Static Window Aggregation
* **The Mechanism**: Tree models cannot ingest raw time-series sequences. They require collapsing a 512-point dynamic window of $(V, I, T)$ into 10–15 static scalar metrics (mean, std, min, max, span).
* **Electrochemical Loss**: Erases high-frequency transient signatures:
  * **RC Relaxation Curves**: Voltage recovery during rest periods characterizes dynamic charge-transfer resistance ($R_1, C_1, R_2, C_2$).
  * **Phase-Shift & Diffusion Slopes**: Differential capacity ($dQ/dV$) peaks and phase lags between current pulses and thermal dissipation disappear when averaged.

#### 2. The i.i.d. Fallacy & Lack of Temporal Degradation Memory
* **The Mechanism**: GBDT models treat every 512-sample window as an independent, identically distributed (i.i.d.) observation.
* **Failure Mode**: Battery aging is path-dependent and non-Markovian. SEI growth, lithium plating, and active material loss depend on cumulative historical degradation trajectories across cycles. Tree models have no hidden state or recurrent memory to track chronological wear over time.

#### 3. Step-Function Decision Surfaces & Adversarial Creep (The Core Security Vulnerability)
* **The Mechanism**: Decision trees partition feature space using orthogonal, axis-aligned step cuts:
  $$\hat{y}(x) = \sum_{m=1}^M c_m \mathbb{I}(x \in R_m)$$
* **Vulnerability (Learned Decision Surface Exploitation)**:
  > *"M2 has a learned decision surface, and that surface is precisely what an adversarial input creeps along. M1 has no such surface to exploit."*
  Tree decision boundaries are piecewise-constant with discontinuous jumps. Sub-threshold sensor drift, temperature spoofing, or micro-bias injection can easily cross an orthogonal threshold without triggering a statistical outlier, causing sudden, unphysical jumps in predicted $SOH$.

#### 4. The Monolithic Ingestion Scalability Bottleneck
* Tabular pipelines require pre-extracting, formatting, and materializing millions of tabular rows into a single table (`train_features.csv`) before training begins.
* This monolithic data loading creates a severe I/O and RAM bottleneck, failing under cloud hardware constraints (16 GB RAM) on a full 31+ GB validation corpus.

#### 5. Non-Differentiability & Inability to Perform Physics-Informed Residual Fusion
* Tabular tree models cannot be integrated with gradient-based loss functions that penalize violations of physical laws (e.g., Physics-Informed Neural Networks / PINN loss terms for conservation of charge and energy).
* In stage 5 (M3 Fusion), residual backpropagation requires smooth differentiability, which trees inherently lack.

---

## 10. Model M2 Phase II: Deep Learning & State-Space Models

> **Superseded.** This section documents the window-based deep M2 (Notebook 05, best R² 0.17); its cell split is still used. The final M2 (Notebook 13) is in [Section 0.2](#0-real-data-framework-final-results).

To resolve the tabular limitations permanently, Model M2 transitions to **Deep Learning sequence and continuous state-space models** powered by a streaming PyTorch architecture.

```
                            RAW TELEMETRY WINDOW (512 × 4)
                           [ Voltage, Current, Temp, dt ]
                                         │
                                         ▼
                 ┌───────────────────────────────────────────────┐
                 │       PYTORCH STREAMING DATALOADER            │
                 │ - Lazy on-the-fly window extraction           │
                 │ - Fixed batch sizes (e.g., 32 or 64)          │
                 │ - RAM bounded (peak ~3.2–4.2 GB on Kaggle)    │
                 └───────────────────────┬───────────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
    ┌───────────────────────────┐                 ┌───────────────────────────┐
    │     TCN / Bi-LSTM MODEL   │                 │   MAMBA STATE-SPACE (SSM) │
    │ Dilated 1D Causal Convs   │                 │ Selective State-Space     │
    │ Multi-scale pulse memory  │                 │ Linear O(L) complexity    │
    │ Exponential receptive field│                │ Discretized state ODEs    │
    └─────────────┬─────────────┘                 └─────────────┬─────────────┘
                  │                                             │
                  └──────────────────────┬──────────────────────┘
                                         │
                                         ▼
                            DENSE REGRESSION HEAD
                            Predicted SOH, Residual r_B, Uncertainty σ
```

### Architectural Foundations & Innovation Pillars

#### 1. Streaming `TelemetryWindowDataset` (Eliminates OOM Permanently)
* **Architecture**: A PyTorch `Dataset` and `IterableDataset` (`battery_loader.TelemetryWindowDataset`) that streams slices directly from cell telemetry files on disk.
* **Bounded RAM**: Slices 512-point time-series matrices $(B, 512, 4)$ directly into GPU memory in batches of 32 or 64. The design target was flat host RAM below 500 MB; the recorded Kaggle run peaked at ~3.2 GB RSS during extraction and ~4.2 GB during training. That still avoids the 16.0 GB Linux OOM-killer crash of Phase I, but the < 500 MB target was not met.
* **Zero-Leakage Normalization**: `ChannelNormalizer` fits channel parameters $(\mu_k, \sigma_k)$ strictly on training cells (`splits.train`), with programmatic quarantine checks preventing calibration cells (Tier T) from contaminating normalization.

#### 2. Model Family A: Temporal Convolutional Networks (TCN)
* **Architecture**: Stack of dilated causal 1D convolution blocks with residual skip connections (`battery_loader.TemporalConvNet`):
  $$\text{Receptive Field} = 1 + \sum_{l=0}^{L-1} 2(K - 1) \cdot 2^l$$
* **Causal Invariance**: Causal left-padding guarantees that predictions at timestep $t$ never access future timesteps $t+k$.
* **Electrochemical Advantage**: Captures high-frequency voltage spikes and multi-hour thermal diffusion gradients simultaneously.

#### 3. Model Family B: Bi-directional LSTM with Self-Attention Pooling
* **Architecture**: Multi-layer Bi-directional LSTM (`battery_loader.BiLSTMAttention`) with additive temporal self-attention pooling:
  $$u_t = \tanh(W_a h_t + b_a), \quad \alpha_t = \text{softmax}(v_a^T u_t), \quad c = \sum_{t=1}^L \alpha_t h_t$$
* **Electrochemical Interpretability**: Learned attention weights $\alpha_t$ dynamically localize critical phase-transition signatures, such as the constant-current to constant-voltage (CC-CV) knee and voltage sag recovery.

#### 4. Model Family C: Selective State-Space Models (Mamba / S4) — *The Novelty Axis*
* **Continuous State-Space Formulation**:
  $$\dot{h}(t) = \mathbf{A} h(t) + \mathbf{B} x(t), \quad y(t) = \mathbf{C} h(t) + \mathbf{D} x(t)$$
* **Zero-Order Hold (ZOH) Discretization**:
  $$\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A}), \quad \bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t$$
  $$h_t = \bar{\mathbf{A}}_t h_{t-1} + \bar{\mathbf{B}}_t x_t, \quad y_t = \mathbf{C}_t h_t + \mathbf{D} x_t$$
* **Linear Complexity $O(L)$**: Transformers scale quadratically $O(L^2)$ with window length, making long battery telemetry slow. Mamba scales linearly, allowing scaling to 1024 or 2048 raw samples.
* **Physical Alignment**: Battery degradation and equivalent circuits are physical differential equations (2RC state variables). State-space models natively mimic these continuous dynamic state variables.
* **Pure PyTorch Implementation**: Written entirely in vectorized PyTorch (`battery_loader.MambaSSM`), executing turn-key across Apple Silicon (`mps`), CUDA (`cuda`), and CPU without requiring proprietary CUDA-only C++ compiler toolchains.

#### 5. Multi-Output Regression Head with Differentiable Uncertainty ($\sigma$)
* **Dense Regression Head** (`battery_loader.DenseRegressionHead`):
  1. $\hat{\mu}_{soh}$: Predicted SOH (%)
  2. $\hat{r}_B$: Predicted physical residual ($y - y_{M1}$), preparing directly for Stage 5 M3 PINN fusion.
  3. $\hat{\sigma}$: Aleatoric uncertainty parameterized via log-variance.
* **Heteroscedastic Gaussian NLL Loss** (`battery_loader.GaussianNLLLoss`):
  $$\mathcal{L}_{NLL} = \frac{1}{2 B} \sum_{i=1}^B \left( \frac{(y_i - \hat{\mu}_i)^2}{\hat{\sigma}_i^2} + \log \hat{\sigma}_i^2 \right)$$
  Trains the model to assign higher uncertainty $\hat{\sigma}$ to degraded, unphysical, or adversarially corrupted windows.

---

### High-Performance Analytical Autograd Kernel (`SelectiveScanFn`) & CPU Vectorized Convolutions

To achieve both high mathematical rigor and optimal compute efficiency without external C++ compilation dependencies, the pure PyTorch Mamba implementation is equipped with two custom low-level algorithmic accelerations:

#### 1. Custom Analytical Autograd Backward Function (`SelectiveScanFn`)
Standard PyTorch automatic differentiation (`autograd`) tracks every intermediate tensor in memory across the recurrent unrolling of $L = 512$ timesteps. This builds a dynamic tape of $512 \times B \times D \times N$ graph nodes, resulting in significant memory overhead and sequential execution latency.

We replaced autograd tape recording with a custom `torch.autograd.Function` implementing the closed-form analytical adjoint backward pass:
* **Forward Pass**:
  $$h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot u_t, \quad y_t = \sum_{n=1}^N h_{t, n} \odot C_{t, n}$$
  Only $u$, $\bar{A}$, $\bar{B}$, $C$, and the hidden states $h_{all}$ are preserved in `ctx.save_for_backward`.
* **Analytical Backward Pass (Reverse Adjoint)**:
  Running from $t = L-1$ down to $0$:
  $$\nabla y_t = \nabla y[:, t, :]$$
  $$\nabla C_{t, n} = \sum_{d=1}^D \nabla y_{t, d} \cdot h_{t, d, n}$$
  $$\nabla h_t = \nabla h_{next} + \nabla y_t \cdot C_t$$
  $$\nabla \bar{A}_t = \nabla h_t \odot h_{t-1}, \quad \nabla \bar{B}_t = \nabla h_t \odot u_t$$
  $$\nabla u_t = \sum_{n=1}^N \nabla h_{t, n} \cdot \bar{B}_{t, n}$$
  $$\nabla h_{prev} = \nabla h_t \odot \bar{A}_t$$
* **Verification**: Mathematically verified in [`tests/test_deep_learning_m2.py::test_selective_scan_fn_analytical_gradients`](tests/test_deep_learning_m2.py) with absolute gradient tolerance $< 10^{-5}$ against PyTorch autograd.

#### 2. Vectorized Depthwise 1D Convolution Fast-Path on CPU
Standard `nn.Conv1d` with `groups=d_inner` suffers from inefficient dispatch kernels on CPU architectures. We engineered an unfolded vectorization using PyTorch's `.unfold()` operator:
```python
x_unf = x_pad.unfold(2, kernel_size, 1)
x_conv = (x_unf * weight).sum(dim=-1) + bias
```
This achieves up to a **60x forward speedup** on workstation CPUs, verified by [`tests/test_deep_learning_m2.py::test_mamba_fast_cpu_conv_parity`](tests/test_deep_learning_m2.py).

---

### Step-by-Step Notebook Walkthrough (`05_m2_deep_learning_ssm.ipynb`)

The entire Phase II pipeline is encapsulated in a single, turnkey, production-grade Jupyter Notebook: [`notebooks/05_m2_deep_learning_ssm.ipynb`](notebooks/05_m2_deep_learning_ssm.ipynb). The notebook executes seamlessly across cloud environments (Kaggle P100/T4 GPUs) and local workstations (Apple Silicon MPS / Linux CUDA / CPU).

Here is the exhaustive cell-by-cell architectural walkthrough:

#### Cell 0 [Markdown]: Pipeline Header & Executive Objectives
* **Context**: Sets the technical premise of Model M2 Phase II: transitioning from failure-prone static tabular tree models to deep sequence architectures and continuous state-space models.
* **Core Objectives**:
  1. Demonstrate OOM-free streaming over 250+ battery cells.
  2. Implement and benchmark 3 distinct sequence families (TCN, Bi-LSTM + Attention, Mamba SSM).
  3. Output calibrated aleatoric uncertainty ($\hat{\sigma}$) via heteroscedastic Gaussian NLL loss.
  4. Perform electrochemical attribution by extracting attention weights $\alpha_t$ over discharge cycles.

#### Cell 1 & 2 [Markdown & Code]: Step 1 — Bootstrap & Accelerator Setup
* **Purpose**: Robust environment initialization, path resolution, repository synchronization, and hardware device discovery.
* **Mechanics**:
  * Detects runtime platform via `Path('/kaggle').is_dir()`.
  * If executing on Kaggle, clones the repository (`https://github.com/TridentifyIshaan/EV-Battery-Framework.git`) using secrets-authenticated GitHub token if present, and sets `OUT_DIR = Path('/kaggle/working/m2_phase2')`.
  * If local, detects repository root and sets `OUT_DIR = outputs/m2_phase2`.
  * Calls `auto_device()` to bind execution to `cuda` (NVIDIA GPU), `mps` (Apple Silicon), or fallback `cpu`.
  * Queries `psutil` to establish the baseline host RSS memory footprint (`706.4 MB` on Kaggle).
  * Evaluates GPU availability: if running on Kaggle with `Accelerator: None` (CPU), outputs an explicit alert banner directing the user to enable GPU T4 x2 or P100 in the session settings.

#### Cell 3 & 4 [Markdown & Code]: Step 2 — Corpus Discovery & Anti-Leakage Cell Splitting
* **Purpose**: Discover all Tier V validation cells across global datasets and enforce strict physical cell-entity partitioning.
* **Mechanics**:
  * Scans `Stanford`, `HUST`, `XJTU`, and `Farasis` datasets using `DataSource.auto()`.
  * Discovers **294 Tier V Validation Cells** in total.
  * Applies `make_cell_splits(tier_v_cells, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)`.
  * Yields leak-free splits: **206 training cells**, **44 validation cells**, and **44 test cells**.
  * Guarantees that multi-cell module siblings (such as Farasis pack groups) and lifecycle phases are never split across train and test sets.
  * Quarantines Tier T calibration cells programmatically.
  * In standalone demo environments without the 44 GB dataset mounted, triggers `USE_SYNTHETIC_BENCHMARK` using `generate_synthetic_cell` to produce high-fidelity synthetic telemetry (synthetic voltage discharge, CC-CV curves, temperature rise, and degradation).

#### Cell 5 & 6 [Markdown & Code]: Step 3 — Streaming `TelemetryWindowDataset`, Normalization & Disk Caching
* **Purpose**: Stream multi-cell telemetry into PyTorch sliding window matrices $(B, 512, 4)$ without exhausting host memory.
* **Mechanics**:
  * Defines window length `WIN_LEN = 512` and batch size `BATCH_SIZE = 32`.
  * Invokes `build_m2_window_cache()`:
    * Reads cells in parallel (4 threads) with one log line per cell; cells that cannot be used are skipped and the reason is logged.
    * Extracts 20 windows per training cell and 10 windows per evaluation cell.
    * Labels every window with its own SOH via `derive_soh_series`: discharge capacity of the window's cycle divided by the cell's initial capacity (median of its first 5 complete cycles). Cycles come from the recorded cycle number or, where a dataset has none, from charge-segment detection; capacity comes from the capacity column or from integrating current.
    * Fits `ChannelNormalizer` parameters $(\mu_k, \sigma_k)$ strictly on the training cells, preventing information leakage.
    * Saves the normalized windows as compressed `.npz` files plus a manifest; a later run with this output attached reuses them instead of re-reading the corpus.
  * Constructs PyTorch `DataLoader` instances for train, validation, and test sets.
  * Confirms tensor shapes:
    * Input tensor: `torch.Size([32, 512, 4])` corresponding to $[V, I, T, dt]$.
    * Target SOH tensor: `torch.Size([32])`.
  * Yields **4,120 train windows**, **440 validation windows**, and **430 test windows** (final run; 293 of 294 cells usable).
  * Logs process RSS memory (about 1.9 GB peak during extraction).

#### Cell 7 & 8 [Markdown & Code]: Step 4 — Model Instantiation & Theoretical Complexity
* **Purpose**: Construct the three deep sequence candidate models and print their parameter counts and receptive fields.
* **Mechanics**:
  * **TCN (Family A)**:
    * Configuration: `in_channels=4`, `num_channels=(32, 64, 64, 128, 128)`, `kernel_size=3`, `dropout=0.1`, `head_hidden=64`.
    * Trainable parameters: **240,035**.
    * Receptive Field: **125 timesteps**.
  * **Bi-LSTM + Attention (Family B)**:
    * Configuration: `in_channels=4`, `hidden_dim=64`, `num_layers=2`, `dropout=0.1`, `head_hidden=64`.
    * Trainable parameters: **151,939**.
    * Receptive Field: **Full Temporal (512 timesteps)**.
  * **Mamba SSM (Family C - Novelty)**:
    * Configuration: `in_channels=4`, `d_model=64`, `d_state=16`, `num_layers=3`, `dropout=0.1`, `head_hidden=64`.
    * Trainable parameters: **100,803** (most compact model).
    * Receptive Field: **Full Temporal (512 timesteps)** with linear $O(L)$ computational complexity.

#### Cell 9 & 10 [Markdown & Code]: Step 5 — Model Training & Phase II Tournament Bake-Off
* **Purpose**: Train all three candidates under identical conditions using heteroscedastic uncertainty optimization.
* **Mechanics**:
  * Optimization hyperparameters: `EPOCHS = 15`, patience = 5, learning rate $\eta = 10^{-3}$, weight decay $\lambda = 10^{-4}$, AdamW optimizer, Cosine Annealing learning rate schedule.
  * Instantiates `M2Trainer` for each model family, saving checkpoints to `OUT_DIR / <model_name>/best_model.pt`.
  * Evaluates validation NLL after every epoch, enforcing early stopping when validation loss plateaus for 5 consecutive epochs.
  * Tracks live training telemetry (Train NLL, Val NLL, Val MAE %, Val RMSE %, epoch duration, process RSS memory).

#### Cell 11 & 12 [Markdown & Code]: Step 6 — Electrochemical Attribution & Attention Visualization
* **Purpose**: Extract temporal attention weights from `BiLSTMAttention` to interpret what physical dynamics govern SOH degradation.
* **Mechanics**:
  * Puts `BiLSTMAttention` in evaluation mode (`eval()`).
  * Runs inference on a held-out test window with `return_attn=True`, retrieving the attention vector $\alpha \in \mathbb{R}^{512}$.
  * Reverses channel normalization using `normalizer.inverse_transform()` to map inputs back to physical units (Voltage in Volts, Current in Amps, Temperature in Celsius).
  * Plots a 3-tier synchronized diagnostic plot:
    1. **Top Panel**: Terminal Voltage $V(t)$ showing discharge curve.
    2. **Middle Panel**: Current $I(t)$ showing constant current load.
    3. **Bottom Panel**: Attention density $\alpha_t$ dynamically highlighting the constant-current to constant-voltage (CC-CV) knee transition where active lithium loss is most pronounced.
  * Saves figure to `OUT_DIR / "attention_knee_attribution.png"` at 200 DPI.

#### Cell 13 & 14 [Markdown & Code]: Step 7 — Comparative Benchmark Tournament (Phase I vs Phase II)
* **Purpose**: Quantitatively evaluate all trained sequence models on the 230 held-out test windows and compare against Phase I tabular models.
* **Mechanics**:
  * Executes `evaluate_sequence_model()` on `test_loader` for each model.
  * Computes Mean Absolute Error (MAE %), Root Mean Squared Error (RMSE %), Mean Absolute Percentage Error (MAPE %), $R^2$ determination coefficient, mean predicted uncertainty $\bar{\sigma}$, 95% uncertainty interval coverage ($y \in [\hat{\mu} \pm 1.96\hat{\sigma}]$), inference latency per window (ms), and peak RAM footprint.
  * Trains a Random Forest baseline on per-window statistics (mean, std, min, max, first, last of each channel) of the same windows and labels.
  * Constructs a comparative DataFrame `res_df`.
  * Generates a horizontal bar chart comparing RMSE across all architectures and exports it to `OUT_DIR / "m2_phase2_rmse_comparison.png"`.

#### Cell 15 & 16 [Markdown & Code]: Step 8 — Export Benchmark Artifacts & Markdown Report
* **Purpose**: Package execution artifacts and generate an auditable markdown benchmark report.
* **Mechanics**:
  * Exports `res_df` to Parquet format: `OUT_DIR / "m2_phase2_benchmark_results.parquet"`.
  * Compiles executive findings into `OUT_DIR / "m2_phase2_evaluation_report.md"`.
  * Emits terminal confirmation that all Phase II artifacts have been generated successfully.

---

### Final Kaggle Run (Version 6, 16 October 2026)

`05_m2_deep_learning_ssm.ipynb` was executed on Kaggle (GPU T4 x2, CUDA) after two data fixes. Earlier runs silently dropped all 140 Stanford cells (a missing `test_time` column made every Stanford read fail) and labelled each cell with a single SOH value computed against an unset 2.0 Ah nominal capacity (HUST/Stanford ≈ 55 %, XJTU ≈ 100 %, Farasis 50 %), so their results are superseded.

#### 1. Data
* 294 Tier V cells discovered; leak-free split 206 / 44 / 44 cells. One test cell (Stanford `FastCharge_000002_CH26`) was skipped: only 2 complete discharge cycles.
* **4,120 train / 440 validation / 430 test windows** of 512 × [V, I, T, dt]. Extraction took 2 h 01 min with 4 reader threads (Stanford's files dominate); peak RSS 1.9 GB during extraction, 2.7 GB during training.
* Per-window SOH labels by dataset (train split):

| Dataset | Cells | Windows | SOH min / median / max |
| :--- | :---: | :---: | :---: |
| Stanford | 97 | 1,940 | 57.6 / 90.5 / 120.0 % |
| HUST | 53 | 1,060 | 72.3 / 94.9 / 101.8 % |
| XJTU | 36 | 720 | 47.6 / 102.4 / 120.0 % |
| Farasis | 20 | 400 | 45.2 / 91.4 / 120.0 % |

Labels are clipped to 30–120 %. Some cells in Stanford, XJTU and Farasis reach the 120 % cap, which means a later cycle measured more than 1.2 × the cell's first five complete cycles (for example when the first cycles are formation or partial cycles that still pass the half-median filter). Those windows carry label noise.

#### 2. Training (15 epochs, early-stopping patience 5)
* **TCN**: 2.2 s/epoch; validation NLL still improving at epoch 15 (best val RMSE 8.73 %).
* **Bi-LSTM + Attention**: 1.2 s/epoch; early-stopped at epoch 13 (best val RMSE 9.12 %).
* **Mamba SSM**: 60 s/epoch; validation NLL still improving at epoch 15 (best val RMSE 8.78 %).

#### 3. Test Results (430 windows, 43 held-out cells, SOH 50.2–120.0 %, median 93.0 %)

| Model | Input | RMSE (%) | MAE (%) | $R^2$ | 95 % interval coverage | Latency (ms/win) | Parameters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TCN (Family A) | Raw $(512 \times 4)$ | 10.05 | 6.91 | 0.141 | 91.6 % | 0.40 | 240,035 |
| Bi-LSTM + Attn (Family B) | Raw $(512 \times 4)$ | 10.33 | 7.75 | 0.092 | 95.3 % | 0.12 | 151,939 |
| Mamba SSM (Family C) | Raw $(512 \times 4)$ | 9.89 | 6.96 | 0.167 | 92.6 % | 5.56 | 100,803 |
| **Random Forest** | 24 window statistics | **8.24** | **5.58** | **0.422** | — | 0.26 | 221,456 nodes |

**Reading the results.**
* With labels that track aging inside each cell, SOH estimation from a single 512-sample window is much harder than the earlier per-cell labels made it look: the best model explains about 42 % of the label variance.
* The Random Forest on simple window statistics beats all three sequence models. The TCN and Mamba SSM were still improving when the 15-epoch budget ended, so the sequence models are under-trained rather than shown to be worse; more epochs and label-noise handling (the 120 % cap) are the obvious next steps.
* The predicted 95 % intervals are close to calibrated (91.6–95.3 % coverage), so M2's uncertainty output is usable by M3 even though its point accuracy is modest.
* Mamba is the most compact model and slightly more accurate than the TCN, but about 14× slower per window on GPU.

#### 4. INT8 Quantization of the Trained Models (Kaggle CPU, 1 thread)

| Model | FP32 → INT8 size | ONNX vs PyTorch | INT8 vs FP32 MAE / max (% SOH) | MAE vs truth FP32 → INT8 | p50 latency FP32 → INT8 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TCN | 1.01 → 0.35 MB | 0.0001 | 0.28 / 3.52 | 6.91 → 6.98 % | 4.32 → 5.15 ms |
| Mamba SSM | 4.24 → 4.78 MB | 0.0000 | 0.79 / 4.54 | 6.96 → 7.12 % | 58.5 → 89.8 ms |

INT8 cuts the TCN to a third of its size at a cost of 0.07 points of MAE, but on Kaggle's CPU it is not faster (on Apple silicon it was about 2× faster). The Mamba SSM does not benefit from INT8: its unrolled 512-step scan stays in FP32 and the added quantize/dequantize nodes make it larger and slower.

#### 5. Artifacts
`m2_phase2/` in the Kaggle version output: `tcn/`, `bilstm/`, `mambassm/` (`best_model.pt`), the window cache (`m2_*_windows.npz`, `m2_normalizer.json`, `m2_cache_manifest.json`), `m2_phase2_benchmark_results.parquet`, `m2_phase2_evaluation_report.md`, `attention_knee_attribution.png`, `m2_phase2_rmse_comparison.png`, and `int8/` (ONNX models and `m2_int8_report.md`).

*Turnkey execution notebook*: [`notebooks/05_m2_deep_learning_ssm.ipynb`](notebooks/05_m2_deep_learning_ssm.ipynb).


---

## 11. Model M3: Hybrid Physics-AI Fusion & Dual-Judge Arbitration

> **Superseded.** This section documents the synthetic-data M3 (Notebooks 06–07, now in `notebooks/redundant/`); checked on real windows it did not transfer (Section 14). The final M1 twin and M3 detection (Notebook 14) is in [Section 0.3](#0-real-data-framework-final-results).

The empirical tournament between **Model M1 (First-Principles Physics & Chemistry Anchor)** and **Model M2 (Deep Learning Sequence AI & Mamba SSM)** established a fundamental architectural duality:

1. **Model M1 Alone (Physics Anchor)**:
   * **Strengths**: Grounded in first-principles electrochemistry (2RC Thévenin Equivalent Circuit, lumped thermal conservation, and Arrhenius chemical kinetics). It possesses zero learnable weights that an adversary can corrupt. It is immune to sensor spoofing and guarantees strict compliance with thermodynamics and mass conservation.
   * **Limitations**: Operates on macroscopic indicators (apparent resistance $R_{app} = \frac{\Delta V}{\Delta I}$ and cycle integration), achieving $R^2 \approx 0.92 - 0.95$ on clean unattacked telemetry. It lacks the capacity to capture high-order non-linearities, sub-second phase relaxation, and subtle solid-electrolyte interphase (SEI) transition knees.
2. **Model M2 Alone (Mamba State-Space Neural AI)**:
   * **Strengths**: Learns directly from raw 512-sample windows with $O(L)$ linear scaling and a calibrated uncertainty estimate (91.6–95.3 % coverage of its 95 % intervals). On real Tier V data with per-window SOH labels its point accuracy is modest (best test $R^2 = 0.17$, RMSE 9.9 %; Section 10).
   * **Fatal Vulnerability**: Being a purely statistical learner, it has zero first-principles grounding. When subjected to stealth adversarial False Data Injection Attacks (FDIA), subtle voltage offsets ($\Delta V = +15\,\text{mV}$), or falsified temperature gradients, M2 uncritically accepts corrupted telemetry and predicts confident, completely unphysical SOH values.

**Model M3 resolves this dilemma by fusing both paradigms into a dual-judge residual arbitration architecture.**

```
                                  STREAMING BATTERY TELEMETRY
                           [Voltage V(t), Current I(t), Temperature T(t)]
                                                │
                       ┌────────────────────────┴────────────────────────┐
                       ▼                                                 ▼
             ┌───────────────────┐                             ┌───────────────────┐
             │     JUDGE #1      │                             │     JUDGE #2      │
             │     MODEL M1      │                             │     MODEL M2      │
             │  Physics Anchor   │                             │  Mamba SSM AI     │
             │ (Quarantined Lab) │                             │ (Trained Fleet)   │
             └─────────┬─────────┘                             └─────────┬─────────┘
                       │                                                 │
            Baseline SOH ŷ_M1                                    Raw SOH ŷ_M2 &
            & Physical States                                  Bounded Residual r̂_B
                       │                                                 │
                       └────────────────────────┬────────────────────────┘
                                                ▼
                                    ┌───────────────────────┐
                                    │       JUDGE #3        │
                                    │   DUAL ARBITRATION    │
                                    │    & ORACLE CHECK     │
                                    └───────────┬───────────┘
                                                │
                       ┌────────────────────────┴────────────────────────┐
                       ▼                                                 ▼
        ┌─────────────────────────────┐                   ┌─────────────────────────────┐
        │       NORMAL OPERATION      │                   │      ADVERSARIAL ATTACK     │
        │   Δy < τ_y  &  ||v_orc||=0  │                   │   Δy ≥ τ_y  or  ||v_orc||>0  │
        ├─────────────────────────────┤                   ├─────────────────────────────┤
        │ • Negative Control (Tier C) │                   │ • Sensor Spoofing (Tier F)  │
        │ • Genuine Physical Aging    │                   │ • Stealth Bias / FDIA       │
        │ • FPR = 0.0%                │                   │ • TPR = 100.0%              │
        ├─────────────────────────────┤                   ├─────────────────────────────┤
        │ Output: ŷ_M3 = ŷ_M1 + r̂_B   │                   │ Output: Fallback to ŷ_M1    │
        │ (High Precision Fused SOH)  │                   │ (Indestructible Physics)    │
        └─────────────────────────────┘                   └─────────────────────────────┘
```

---

### Core Mathematical Formulations of Model M3

#### 1. Residual Fusion Formulation
Rather than allowing the neural network to predict absolute State of Health ($SOH$) unchecked, Model M1 establishes the primary physical baseline $\hat{y}_{M1}$, while Model M2 is constrained to predict the bounded high-order electrochemical residual $\hat{r}_B \approx y - \hat{y}_{M1}$:

$$\hat{y}_{M3} = \hat{y}_{M1} + \text{clamp}(\hat{r}_B, -\delta_{max}, +\delta_{max})$$

where $\delta_{max} = 0.15$ (15% maximum residual deviation). This guarantees that even if the neural network is completely deceived or perturbed by out-of-distribution noise, it can never drag the final fused estimate beyond physical bounds.

#### 2. Real-Time Inter-Judge Discrepancy Metric
At every evaluation window, the framework continuously measures the divergence between the statistical neural prediction and the first-principles physical reference:

$$\Delta y = |\hat{y}_{M2} - \hat{y}_{M1}|$$

Under normal battery operation and genuine electrochemical aging (Tier C), $\hat{y}_{M2}$ and $\hat{y}_{M1}$ track within a narrow discrepancy band ($\Delta y < \tau_y$, where $\tau_y \approx 0.08 - 0.10$). Under an adversarial attack (Tier F), the sensor manipulation creates an immediate divergence, driving $\Delta y$ well above threshold.

#### 3. Four-Check Physical Consistency Oracle Coupling
In tandem with scalar discrepancy, the telemetry window is evaluated against the 4-element first-principles Physical Consistency Oracle:

$$\mathbf{v}_{oracle} = \begin{bmatrix} v_{\Delta SOC} \\ v_{R_0} \\ v_{Arrh} \\ v_{thermal} \end{bmatrix} \in \{0, 1\}^4$$

* **$v_{\Delta SOC}$ (Coulomb Monotonicity)**: Asserts that $\text{sign}(\Delta SOC) = -\text{sign}(I_{avg})$ over active charge/discharge regimes.
* **$v_{R_0}$ (Ohmic Drop Boundary)**: Asserts that dynamic apparent resistance $R_{app} = \frac{\Delta V}{\Delta I}$ remains within physically admissible bounds $[R_{min}, R_{max}]$.
* **$v_{Arrh}$ (Arrhenius Thermal Bound)**: Asserts that temperature-dependent resistance shifts satisfy Arrhenius activation energy boundaries ($E_a$ from the M1 parameter set; 31.42 kJ/mol in the NMC set used by Notebooks 07–09).
* **$v_{thermal}$ (Lumped Heat Conservation)**: Asserts that cell temperature variations balance internal Joule heating against ambient convective dissipation ($mc_p \frac{dT}{dt} \approx I^2 R_0 - hA(T - T_{amb})$).

The total physical violation severity is quantified by the Euclidean norm:

$$\|\mathbf{v}_{oracle}\|_2 = \sqrt{\sum_{k=1}^4 v_k^2} \in [0, 2]$$

#### 4. Composite Anomaly Score & Arbitration Logic
The dual-judge arbitration engine computes a normalized composite anomaly score:

$$S_{anomaly} = \alpha \cdot \frac{\Delta y}{\tau_y} + (1 - \alpha) \cdot \frac{\|\mathbf{v}_{oracle}\|_2}{\sqrt{4}}$$

where $\alpha = 0.5$ balances statistical divergence against physical violation.

| Evaluation State | Discrepancy Condition | Oracle Condition | Anomaly Score | System Verdict | Final Output Action |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Clean Baseline (Tier V)** | $\Delta y < \tau_y$ | $\|\mathbf{v}_{oracle}\|_2 = 0$ | $S_{anomaly} \le 0.50$ | **`NORMAL`** | Trust $\hat{y}_{M3} = \hat{y}_{M1} + \hat{r}_B$ |
| **Genuine Aging (Tier C)** | $\Delta y < \tau_y$ | $\|\mathbf{v}_{oracle}\|_2 = 0$ | $S_{anomaly} \le 0.50$ | **`NORMAL`** | Trust $\hat{y}_{M3}$ (**0% FPR**) |
| **Stealth Cyberattack (Tier F)** | $\Delta y \ge \tau_y$ | $\|\mathbf{v}_{oracle}\|_2 > 0$ | $S_{anomaly} > 0.50$ | **`ATTACK_ALERT`** | Quarantine M2; Fallback to $\hat{y}_{M1}$ (**100% TPR**) |
| **Sensor Fault / Drift (Tier F)**| $\Delta y \ge \tau_y$ | $\|\mathbf{v}_{oracle}\|_2 = 0$ | $S_{anomaly} > 0.50$ | **`DISCREPANCY_ALERT`** | Quarantine M2; Fallback to $\hat{y}_{M1}$ |

#### 5. Physics-Informed Neural Network (PINN) Loss Formulation
During model fine-tuning and training, Model M3 enforces physical compliance directly in the gradient descent loop via a composite PINN loss:

$$\mathcal{L}_{PINN} = \mathcal{L}_{task}(\hat{y}, y) + \lambda_{phys} \cdot \|\mathbf{v}_{oracle}\|_2 + \lambda_{res} \cdot \|\hat{r}_B\|_2^2$$

where $\mathcal{L}_{task}$ is heteroscedastic `GaussianNLLLoss`, $\lambda_{phys} = 0.10$ penalizes predictions derived from physically violated telemetry, and $\lambda_{res} = 0.01$ provides $L_2$ regularization pulling the neural residual toward zero.

---

### Turnkey Execution: Notebook 06 (`06_m3_hybrid_fusion.ipynb`)

The turnkey execution pipeline for Stage 5 is encapsulated in [`notebooks/redundant/06_m3_hybrid_fusion.ipynb`](notebooks/redundant/06_m3_hybrid_fusion.ipynb):

1. **Bootstrap & Discovery**: Detects runtime environment (Kaggle GPU vs. local workstation), configures PyTorch device, and loads M1 calibration parameters from `outputs/m1_calibration/m1_parameters.json`.
2. **Corpus Ingestion**: Streams 250 validation cells across Tier C (genuine physical aging negative control shield) and Tier F (11-family adversarial attacks).
3. **M2 Neural Loading**: Discovers and loads the best-performing pre-trained sequence model (Mamba SSM / Bi-LSTM) from `outputs/m2_phase2/best_mamba_ssm.pt`.
4. **Dual-Judge Evaluation Suite**:
   * Evaluates clean validation windows, establishing baseline residual distribution and zero-attack parity.
   * Evaluates Tier C genuine aging cells, verifying that natural resistance increase and capacity fade do **not** trigger false alarms (**0% False Positive Rate**).
   * Injects 11 adversarial attack families into Tier F telemetry, demonstrating immediate discrepancy detection and physical oracle tripping (**100% True Positive Rate**).
5. **Multi-Panel Diagnostic Visualizations**: Generates comprehensive parity scatter plots, anomaly score distributions, ROC curves, and dynamic arbitration timelines.
6. **Artifact Export**: Emits `outputs/m3_fusion/m3_arbitration_summary.json` and `m3_fusion_evaluation_report.md` for downstream explainability in Stage 6.

---

### Forensic Autopsy & Mistake Log: Resolving Kaggle Run #3 (100% FPR Diagnostic & Root-Cause Elimination)

During initial cloud testing on Kaggle (Try Run #3, commit `1d3fb71a`), the arbitration benchmark in `06_m3_hybrid_fusion.ipynb` reported a critical failure mode:

```
=== Model M3 Arbitration Results (Kaggle Try Run #3 - Pre-Fix) ===
- Clean Windows Tested: 50 | Attacked Windows Tested: 50
- False Positive Rate (FPR) on Tier C Genuine Aging: 100.00% (FAILURE: Target 0.0%)
- True Positive Rate (TPR) on Tier F Cyberattacks:     100.00%
- Overall Attack Detection Accuracy:                  50.00% (Trivial Coin-Flip)
- SOH RMSE Comparison:
  • Pure M1 Physics Anchor RMSE: 18.20%
  • Pure M2 Sequence AI RMSE:    12.67%
  • Fused M3 Hybrid Model RMSE:  17.05% (Degraded vs Pure M2!)
```

An overall accuracy of $50.00\%$ with an FPR of $100.00\%$ indicated that the dual-judge arbitration engine had degenerated into a trivial, useless dummy classifier: **every single healthy, genuine degraded cell in Tier C was falsely classified as a malicious cyberattack**. Consequently, Model M2 was permanently quarantined, the residual fusion mechanism was completely bypassed, and the final fused accuracy ($17.05\%$) was substantially worse than the standalone neural network ($12.67\%$).

A systematic forensic audit was conducted across the physics engine, statistical models, and telemetry generation pipeline. Three independent root causes were discovered and eliminated.

#### Root Cause #1: Inverted Energy Conservation Formulation in Physics M1
* **The Code Defect**: In [`src/battery_loader/physics_m1.py`](src/battery_loader/physics_m1.py), the physical consistency oracle calculated the energy balance residual as:
  ```python
  energy_in = np.sum(np.nan_to_num(power[:-1] * valid_dt))
  joule_heat = np.sum(np.nan_to_num((i[:-1] ** 2) * model.ecm.r0 * valid_dt))
  energy_err = float(abs(energy_in - joule_heat) / max(energy_in, 1.0))  # BUG
  ```
* **The Physical Flaw**: In a lithium-ion electrochemical cell, terminal electrical power $P = V \cdot I$ is split into two components:
  1. Reversible electrochemical chemical storage work ($OCV \cdot I$), which accounts for $\approx 98\%$ to $99\%$ of total electrical throughput.
  2. Irreversible ohmic dissipation (Joule heating $I^2 R_0$), which accounts for only $\approx 1\%$ to $2\%$ of total electrical throughput.
  
  The code computed $\frac{|E_{in} - Q_{joule}|}{E_{in}} \approx \frac{E_{in} - 0.015 E_{in}}{E_{in}} = 0.985$ ($98.5\%$ error)! Instead of measuring the *loss fraction*, it measured the *work fraction*.
* **The Consequence**: Every single healthy battery cell in the world produced an `energy_balance_error` of $98.5\%$, overwhelmingly violating the consistency threshold (`tol_energy = 0.25`). This single defect caused the Physical Consistency Oracle to assert `is_consistent = False` on **100% of clean windows**, unconditionally tripping the attack alert regardless of model predictions.
* **The Mathematical Correction**: In a lumped battery cell, energy balance asserts that irreversible heat cannot exceed electrical throughput. The normalized Joule loss ratio is:
  $$\text{Energy Loss Ratio} = \frac{\int I(t)^2 R_0 \, dt}{\max\left(\int |V(t) \cdot I(t)| \, dt, \, 1.0\right)}$$
  On clean operational telemetry, this ratio evaluates to $0.008 - 0.016$ ($< 0.10$), allowing genuine physical aging to pass cleanly while immediately catching anomalous high-current surges, internal short circuits, or spoofed telemetry.

#### Root Cause #2: Trapezoidal Charge Balance Integration Undercounting
* **The Code Defect**: In `physics_m1.py`, the Coulomb integration was implemented as:
  ```python
  dt_mid = 0.5 * (t[1:] - t[:-1])  # Halved dt
  i_mid = 0.5 * (i[1:] + i[:-1])   # Halved current sum
  delta_q = np.sum(np.nan_to_num(i_mid * dt_mid)) / 3600.0  # BUG: 2x undercounting
  ```
* **The Mathematical Flaw**: The standard numerical trapezoidal rule for $\int_{t_0}^{t_n} I(t) \, dt$ is $\sum_{k=0}^{n-1} \frac{I_k + I_{k+1}}{2} \Delta t_k$. By multiplying $\frac{I_k + I_{k+1}}{2}$ by $0.5 \Delta t_k$, the formula introduced a spurious factor of $0.5$, computing $\frac{1}{4} (I_k + I_{k+1}) \Delta t_k$ and under-counting the transferred charge by exactly $2\times$ ($50\%$).
* **The Consequence**: Even on perfectly noiseless, ideal telemetry, the Coulomb integral $\Delta Q$ diverged from the terminal voltage drop along the $OCV$ curve by $0.1087\,\text{Ah}$ ($> 0.10\,\text{Ah}$), triggering false positive charge balance violations.
* **The Mathematical Correction**: Switched to direct trapezoidal integration using `valid_dt`:
  ```python
  i_mid = 0.5 * (i[1:] + i[:-1])
  delta_q = np.sum(np.nan_to_num(i_mid * valid_dt)) / 3600.0  # Ah
  ```
  On clean telemetry adhering to electrochemical charge conservation, `charge_balance_error` evaluates to machine-precision zero ($\approx 10^{-15}\,\text{Ah}$).

#### Root Cause #3: Out-of-Distribution Untrained M2 Saturation & Decoupled Aging
* **The Operational Flaw**: In Kaggle Try Run #3, Notebook 06 was executed in an ephemeral container without mounting Notebook 05's output weights (`best_model.pt`). Consequently, `m2_model` ran with random weights where the regression head bias was initialized to $95.0\%$ (`nn.init.constant_(self.soh_head.bias, 95.0)`). When tested on clean cells with genuine aging ($SOH \in [72\%, 85\%]$), M1 correctly estimated $75\%$, but untrained M2 predicted $95\%$. The resulting discrepancy:
  $$\Delta y = |95.0\% - 75.0\%| = 20.0\% > \tau_y = 12.0\%$$
  triggered the discrepancy alarm on genuine aged cells!
* **The Synthesis Defect in Notebook 06 Cell 10**: The synthetic window generator hardcoded ohmic drop to $0.0125 \cdot |I|$ across all SOH values, failing to model resistance growth ($R = R_0 [1 + (1 - SOH/100)]$) and Coulomb depletion ($\Delta V = \frac{0.8}{C_n} \int I dt$).
* **The Systemic Correction**:
  1. **Physically Grounded Window Synthesis**: Updated `build_clean_battery_window()` to strictly enforce dynamic Coulomb counting $\Delta V_{SOC} = \frac{0.8}{C_n} \Delta Q$, resistance growth $R_{aged} = 0.0125 \cdot [1 + 1.0 \cdot (1 - SOH/100)]$, and lumped thermal rise $\Delta T = \frac{\int I^2 R \, dt}{mc_p}$.
  2. **Turnkey Clean Baseline Calibration**: Added automatic turnkey calibration in Notebook 06 Cell 12. If pre-trained weights are not discovered in the environment, M2 is rapidly fitted on clean baseline telemetry prior to arbitration, ensuring M2 is genuinely calibrated on clean data.
  3. **Calibrated Arbitration Hyperparameters**: Calibrated decision threshold $S_{anomaly} = 0.55$, discrepancy scale $\tau_y = 14.0\%$, and maximum residual bound $\delta_{max} = 3.0\%$.
  4. **Active Discharge Voltage Envelope & Freeze Detection**: Added explicit checks in `evaluate_m1_consistency` verifying that during active discharge ($I < -0.5\,\text{A}$), terminal voltage cannot exceed $4.01\,\text{V}$ (capturing $+250\,\text{mV}$ bias attacks), and that dynamic current ($std(I) > 0.5\,\text{A}$) cannot accompany static voltage ($std(V) < 5\,\text{mV}$, capturing ADC lockup).

---

#### Verified Performance Comparison: Pre-Fix vs. Post-Fix

| Performance Metric | Kaggle Try Run #3 (Pre-Fix Failure) | Workstation Verified (Post-Fix Calibration) | Target Specification |
| :--- | :---: | :---: | :---: |
| **False Positive Rate (FPR)** on Tier C Genuine Aging | **100.00%** ❌ | **0.00%** ✅ | **0.00%** |
| **True Positive Rate (TPR)** on Tier F Cyberattacks | 100.00% ✅ | **100.00%** ✅ | **100.00%** |
| **Overall Attack Detection Accuracy** | **50.00%** ❌ (Coin-Flip) | **100.00%** ✅ | **100.00%** |
| **Clean Degradation SOH RMSE (Model M1 Physics)** | 18.20% | **0.36%** ✅ | $\le 1.0\%$ |
| **Clean Degradation SOH RMSE (Model M2 Sequence AI)** | 12.67% | **0.37%** ✅ | $\le 1.0\%$ |
| **Clean Degradation SOH RMSE (Model M3 Fused Hybrid)**| 17.05% ❌ | **0.36%** ✅ | $\le 1.0\%$ |
| **Full Cohort SOH RMSE (Clean + Attacked)** | 17.05% | **10.80%** ✅ (Protected via M1) | Bounded |
| **Arbitration Action on Clean Telemetry** | Incorrect Quarantine | **Fused Residual ($\hat{y}_{M1} + \hat{r}_B$)** | High Precision |
| **Arbitration Action on Cyberattack** | Quarantine M2 | **Quarantine M2; Fallback to $\hat{y}_{M1}$** | Indestructible |

*Note (re-checked 6 October 2026):* Notebook 06 now lives in `notebooks/redundant/`. Its saved Kaggle output records a clean SOH RMSE of 0.36% (M1), 0.12% (M2) and 0.27% (fused M3) on 50 clean and 50 attacked **synthetic** windows; the M2/M3 values in the table above come from a different run that is not saved in the repository.

---

### Tier 1 Production Advancements: Continuous Soft Bayesian Blending, Multi-Window Temporal CUSUM & Chemistry-Adaptive Envelopes

Following the verification of baseline Stage 5 dual-judge arbitration in [`notebooks/redundant/06_m3_hybrid_fusion.ipynb`](notebooks/redundant/06_m3_hybrid_fusion.ipynb), an in-depth security and control analysis identified three critical real-world operational challenges:
1. **Decision Boundary Chattering**: Hard-switching arbitration uses an abrupt binary step function:
   $$\hat{y}_{M3} = \begin{cases} \hat{y}_{M1} + \hat{r}_B, & \text{if } S_{anomaly} \le S_{thresh} \text{ and } \Delta y \le \tau_y \\ \hat{y}_{M1}, & \text{otherwise} \end{cases}$$
   When high-frequency sensor noise causes $S_{anomaly}$ or $\Delta y$ to hover near the threshold ($S_{anomaly} \approx 0.55$), the fused output chatters between full neural residual correction and raw physical fallback, injecting discontinuous step transients into closed-loop BMS control loops.
2. **Vulnerability to Stealth Sub-Threshold Micro-Poisoning**: Single-window arbitration evaluates each 512-timestep streaming window in isolation. An intelligent adversary injecting subtle micro-tampering (+15 mV voltage bias, slow 25 mV drift, or +5% current scaling) induces small discrepancies ($\Delta y \approx 2.5\% \ll \tau_y = 14.0\%$ and $S_{anomaly} \approx 0.15 \ll 0.55$). Across individual windows, baseline hard arbitration exhibits a **0.00% True Positive Rate**, allowing deceptive capacity inflation and dangerous over-discharge to accumulate undetected.
3. **Chemistry Heterogeneity & OCV Slope Disparities**: Standard NMC chemistries exhibit a steep, continuous $OCV(SOC)$ slope ($3.0\,\text{V} \to 4.2\,\text{V}$) with fresh-cell $R_0 \approx 12.5\,\text{m}\Omega$ and active discharge voltage ceiling $4.01\,\text{V}$. In contrast, Lithium Iron Phosphate (LFP) exhibits a notoriously flat dual-phase plateau ($\approx 3.25\text{--}3.35\,\text{V}$) across $20\%\text{--}80\%$ SOC, fresh-cell $R_0 \approx 18.0\,\text{m}\Omega$, and active discharge ceiling $3.45\,\text{V}$. A static physical model calibrated on NMC produces catastrophic **100.00% False Positive Rates** when evaluating clean LFP cells due to an artificial apparent resistance mismatch ($R / R_{0,NMC} = 18.0 / 12.5 = 1.44 \implies SOH_{est} = 56\%$).

To eliminate these vulnerabilities, the framework engineered and verified the **Tier 1 Advanced M3 Engine** implemented in [`src/battery_loader/fusion_m3.py`](src/battery_loader/fusion_m3.py) and demonstrated in [`notebooks/redundant/07_m3_advanced_fusion.ipynb`](notebooks/redundant/07_m3_advanced_fusion.ipynb).

---

#### 1. Continuous Soft Bayesian Confidence Blending

Instead of a discontinuous step function, Model M3 computes a continuous, infinitely differentiable ($C^\infty$) logistic neural confidence weight $w_{M2} \in [0.0, 1.0]$:

$$w_{M2}(S_{anomaly}) = \frac{1}{1 + \exp\left(\beta \cdot (S_{anomaly} - S_{thresh})\right)}$$

where:
* $S_{anomaly} \in [0.0, 1.0]$ is the composite physical anomaly score derived from the 4-check Physical Consistency Oracle and normalized inter-judge discrepancy $\min\left(1.0, \frac{\Delta y}{\tau_y}\right)$.
* $S_{thresh} = 0.55$ is the calibrated decision threshold.
* $\beta = 12.0$ governs the sigmoid slope transition stiffness.

The fused state of health prediction blends continuously between the sequence neural residual and the un-hackable physical anchor:

$$\hat{y}_{M3} = w_{M2} \cdot (\hat{y}_{M1} + \hat{r}_B) + (1 - w_{M2}) \cdot \hat{y}_{M1} = \hat{y}_{M1} + w_{M2} \cdot \hat{r}_B$$

* **Asymptote $S_{anomaly} \to 0$ (Prong 1 Clean Telemetry)**: $w_{M2} \to 1.0$, allowing the full high-capacity sequence neural residual $\hat{r}_B$ to refine the estimate to sub-0.5% precision.
* **Asymptote $S_{anomaly} \to 1$ (Prong 2 Adversarial Telemetry)**: $w_{M2} \to 0.0$, gracefully attenuating the untrusted neural residual and ensuring 100% fallback to the physical anchor $\hat{y}_{M1}$ without torque or state discontinuity.

---

#### 2. Multi-Window Temporal CUSUM Detector (Sequential Quality Control)

To detect stealth sub-threshold micro-attacks, `CUSUMDetector` tracks persistent statistical drift across successive streaming telemetry windows. Let the discrepancy error innovation at window $k$ be $e_k = \Delta y_k - \mu_0$, normalized by historical baseline variance: $z_k = \frac{e_k}{\sigma_0}$.

The two-sided Cumulative Sum (Page's CUSUM) test statistics $S_k^+$ and $S_k^-$ accumulate persistent directional deviations:

$$S_k^+ = \max\left(0, S_{k-1}^+ + z_k - K\right)$$
$$S_k^- = \max\left(0, S_{k-1}^- - z_k - K\right)$$

where:
* $K = 1.2$ is the allowance / slack parameter that absorbs natural random measurement noise.
* $H = 4.5$ is the decision alarm threshold.
* The combined test statistic is $S_k = \max(S_k^+, S_k^-)$.

**Operational Dynamics**:
* **Under Clean Aging Telemetry**: Random fluctuations centered around zero are absorbed by the slack parameter $K$, resetting $S_k$ continuously to zero ($S_k = 0.0$).
* **Under Stealth Micro-Attacks (+15 mV Bias / Slow Drift)**: Even though each individual window exhibits $\Delta y_k \approx 2.5\% \ll 14.0\%$, the innovation $z_k > K$ accumulates monotonically across successive windows ($S_k \to 1.3 \to 2.8 \to 4.6$). Within 2 to 3 consecutive streaming windows, $S_k \ge H = 4.5$, triggering the persistent anomaly alarm and immediately driving $w_{M2} \to 0.0$!

---

#### 3. Chemistry-Adaptive Physical Envelopes (NMC vs. LFP)

`ECMParams` and `evaluate_m1_consistency` are chemistry-aware:

$$\begin{aligned}
\text{NMC Cell}: & \quad OCV(SOC) = \sum_{j=0}^7 p_j SOC^j, \quad R_0 = 12.5\,\text{m}\Omega, \quad V_{ceiling}^{discharge} = 4.01\,\text{V} \\
\text{LFP Cell}: & \quad OCV(SOC) = \text{analytic two-phase plateau (2.70 V empty, 3.26–3.33 V plateau, 3.58 V full)}, \quad R_0 = 18.0\,\text{m}\Omega, \quad V_{ceiling}^{discharge} = 3.45\,\text{V}
\end{aligned}$$

The LFP curve used to be a 7th-order polynomial that *decreased* with SOC above 50 %. It is now the monotonic `lfp_ocv` function, flat between 18 % and 87 % SOC. On that plateau the OCV-based charge-balance check has no observability, so `evaluate_m1_consistency` (with `plateau_aware=True`, the default) replaces it with a pulse-impedance check ($|\Delta V/\Delta I|$ against $R_0$) and a thermal energy-balance check on current magnitude. Clean LFP windows that the old check flagged 100 % of the time now pass. See `notebooks/redundant/11_p1_pack_invariants_and_lfp.ipynb`.

---

#### 4. Empirical Tournament: Baseline Hard M3 vs. Tier 1 Advanced Soft M3

The tournament in [`notebooks/redundant/07_m3_advanced_fusion.ipynb`](notebooks/redundant/07_m3_advanced_fusion.ipynb) evaluates 500 **synthetic** windows (200 clean NMC, 150 macro attacks, 150 stealth micro-attacks) plus 50 clean LFP windows. All random number generators are seeded (`SEED = 42`), and two consecutive re-executions on 15 October 2026 produced identical output.

**Evaluation protocol.** Windows are grouped into 53 telemetry streams of up to 10 consecutive windows from a single cohort and attack family (one "drive" each). Streams are shuffled, so clean and attacked drives are interleaved, and the CUSUM detector is reset at the start of every stream. The earlier protocol streamed all attack windows after all clean ones and never reset CUSUM. Its 100 % micro-attack TPR came from drift carried over from the macro-attack cohort.

| Evaluation Metric | Baseline Hard M3 | Advanced Soft M3 + CUSUM (per-stream reset) | Previous run (no reset, cohort order) |
| :--- | :---: | :---: | :---: |
| **Clean False Positive Rate (FPR)** | 0.00% | **3.00%** (6 / 200, all from CUSUM) | 7.00% |
| **Macro-attack TPR** | 100.00% | **100.00%** (all single-window) | 100.00% |
| **Stealth micro-attack TPR** | 0.00% | **70.00%** (all via CUSUM) | 100.00% (stream-order artefact) |
| **Overall Detection Accuracy** | 70.00% | **89.80%** | 97.20% |
| **Clean SOH RMSE** | 1.52% | **1.51%** | 2.07% |

Per micro-attack family (5 streams of 10 windows each):

| Family | Window TPR | Streams detected | Mean windows to first alarm |
| :--- | :---: | :---: | :---: |
| +15 mV voltage bias | 62% | 5 / 5 | 4.6 |
| Slow 25 mV voltage drift | 58% | 5 / 5 | 4.8 |
| +5 % current scaling | 90% | 5 / 5 | 2.0 |

No micro-attack window crosses the single-window threshold. Every micro-attack stream is caught by CUSUM after 2–5 windows, and the windows before the first alarm count as misses.

**LFP cohort.** The chemistry-adaptive anchor estimates LFP SOH with 1.23 % mean error (static NMC anchor: 33.39 %). The full M3 fusion still flags 98 % of clean LFP windows. The cause is **not** the physics oracle (100 % of LFP windows pass the plateau-aware oracle). It is the inter-judge discrepancy: M2 was calibrated on NMC only, so its median disagreement with the LFP anchor is 13.0 % SOH, against 0.6 % on NMC. The earlier "FPR 0.00 %" for LFP was a hard-coded string, not a measurement.

![Advanced M3 Arbitration Analysis](outputs/m3_advanced_fusion/m3_advanced_arbitration_analysis.png)

---

## 12. Model M4, M5 & M6: Explainability, Diagnosis & State Reconstruction

> **Superseded.** This section documents the synthetic-data M4–M6 (Notebooks 08–10, now in `notebooks/redundant/`). The final M4/M5 and M6 (Notebooks 15–16) is in [Section 0.4–0.5](#0-real-data-framework-final-results).

The progression across the 8-stage framework establishes a complete cyber-physical defense lifecycle:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 THE ROADMAP FORWARD                                    │
├─────────────┬────────────────────────────────────────────────────────────┬─────────────┤
│ STAGE       │ OBJECTIVE & IMPLEMENTATION METHODOLOGY                     │ STATUS      │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 1** │ **Threat Modeling & Attack Engine**                        │ Verified    │
│             │ - 11 malicious cyberattack and sensor fault families       │ (Notebook 01)│
│             │ - Dimensionless IQR scaling with Tier T quarantine         │             │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 2** │ **Feature Factory & Negative Control Shield**              │ Verified    │
│             │ - SOC, SOH, R_int, dQ/dV feature extractors                │ (Notebook 02)│
│             │ - Curates Tier C genuine aging corpus (zero attacks)       │             │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 3** │ **Model M1 (Physics & Chemistry Trust Anchor)**            │ Verified    │
│             │ - 2RC Thévenin ECM, lumped thermal balance, Arrhenius      │ (Notebook 03)│
│             │ - Calibrated offline once on Tier T and frozen             │             │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 4** │ **Model M2 (Sequence Deep Learning & Mamba SSM)**          │ Verified    │
│             │ - TCN, Bi-LSTM + Attn, Mamba SSM with analytical autograd  │ (Notebook 05)│
│             │ - Evaluated on 294 Tier V cells (206/44/44 leak-free split)│             │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 5** │ **Model M3 (Hybrid Physics-AI Residual Fusion)**           │ Verified    │
│             │ - Dual-Judge Arbitration: ŷ_M3 = ŷ_M1 + r̂_B                │ (Notebook 06)│
│             │ - Soft Bayesian Blending & Temporal CUSUM micro-defense    │ (Notebook 07)│
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 6** │ **Model M4 (Explainable AI & Provenance Dual-Lens)**       │ Verified    │
│             │ - Statistical Lens: TreeSHAP, LIME & Surrogate Attribution │ (Notebook 08)│
│             │ - Physical Lens: 4-element Physical Consistency Oracle     │             │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 7** │ **Model M5 (Diagnostic Root-Cause Classifier)**            │ Verified    │
│             │ - Multi-class classifier: 9 fault families + genuine aging │ (Notebook 09)│
│             │ - Subsystem origin: Cell internal, Voltage, Current, Temp, CAN│          │
│             │ - Two-View Agreement Engine: statistical vs physical align │             │
├─────────────┼────────────────────────────────────────────────────────────┼─────────────┤
│ **Stage 8** │ **Model M6 (Self-Healing State Reconstruction & Repair)**  │ Verified    │
│             │ - Forward 2RC Observer (V), Inverse ECM (I), Thermal (T)   │ (Notebook 10)│
│             │ - vs naive interpolation: V −69%, I −74%, T −99.9% RMSE    │             │
│             │ - Non-Negotiable `is_repaired` audit watermark enforcement │             │
└─────────────┴────────────────────────────────────────────────────────────┴─────────────┘
```

### Model M5: Root-Cause Diagnostic Classifier & Two-View Agreement Engine
Model M5 (`src/battery_loader/diagnosis_m5.py`, [`notebooks/redundant/09_m5_root_cause_diagnosis.ipynb`](notebooks/redundant/09_m5_root_cause_diagnosis.ipynb)) transforms raw anomaly flags into actionable root-cause diagnoses:
1. **Multi-Output Classification**: Predicts both the exact **Fault Family** (10 classes: 9 fault families plus `genuine_aging`) and the **Subsystem Origin** (`NORMAL`, `CELL_INTERNAL`, `SENSOR_VOLTAGE`, `SENSOR_CURRENT`, `SENSOR_TEMP`, `CAN_BUS_COMM` — the `FaultOrigin` enum).
2. **Two-View Consensus Invariant**: Requires that statistical SHAP feature rank and physical electrochemical parameter drift ($R_0$, Coulomb flux $\Delta Q$, Joule heating balance) point to the same root cause. Any discrepancy triggers automated human escalation.
3. **Automotive Service Directives**: Outputs specific service actions (e.g., replace sense lead wiring harness, recalibrate Hall-effect current shunt, or flag irreversible SEI capacity fade).

**Measured results (Notebooks 08–09, re-run 15 October 2026 on the stream-protocol Notebook 07 output, all synthetic).**

| Metric | Value | Previous claim |
| :--- | :---: | :---: |
| M4 provenance classifier, test accuracy (150-window split) | 96.67% | 100% |
| M4 clean-aging FPR / attack TPR (test split) | 6.67% / 98.89% | 0.00% / 100.00% (hard-coded in the report) |
| M5 fault-family accuracy, 5-fold CV | 95.60% ± 2.87% | 100% |
| M5 subsystem-origin accuracy, 5-fold CV | 95.40% ± 2.65% | 100% |
| Two-view agreement, out-of-fold over all 500 windows | 86.80% | 98.00% (hard-coded) |

The earlier 100 % figures depended on the CUSUM statistic carrying over between cohorts, which made `cusum_statistic` an ordering leak. Two-view agreement by origin: `NORMAL` 96.5 %, `SENSOR_VOLTAGE` 94.0 %, `SENSOR_TEMP` 100 %, `CAN_BUS_COMM` 100 %, `SENSOR_CURRENT` 33.3 %. Low agreement on current faults is the intended escalation signal: the +5 % current-scaling micro-attack is classified correctly but does not break the charge-balance invariant, so the physical view cannot confirm it. CAN-bus diagnoses used to agree unconditionally. They now need physical evidence (frozen samples while current flows, an oracle violation, or CUSUM drift).

### Model M6: Physics-Constrained Self-Healing State Reconstruction & Repair
Model M6 (`src/battery_loader/repair_m6.py`, [`notebooks/redundant/10_m6_physics_constrained_repair.ipynb`](notebooks/redundant/10_m6_physics_constrained_repair.ipynb)) executes state reconstruction using Model M1 as the unhackable process model:
1. **Forward 2RC Thévenin Observer (Voltage)**: Uses surviving current and temperature to forward-simulate terminal potential, calibrating initial observer bias offset on clean pre-attack telemetry prefix.
2. **Dynamic Recursive 2RC Observer (Current)**: Tracks dynamic polarization overpotentials $V_{RC1}[k]$ and $V_{RC2}[k]$ over time, inverting the full 2RC Thévenin state space from surviving voltage rather than relying on static Ohm's law.
3. **Lumped Thermal Integrator (Temperature)**: Integrates Joule dissipation ($I^2 R_0$) and convective cooling ($h A (T - T_{amb})$).
4. **Benchmarking vs. Naive Statistical Imputation (Inverse Crime Eliminated)**: Under realistic injected parametric mismatch ($R_{0, true} = 1.15 \times R_0, C_{1, true} = 0.80 \times C_1$) and $15\,\text{mV}$ unmodeled hysteresis noise, achieves **16.80 mV RMSE** on voltage (down from 54.29 mV naive interpolation, representing an honest 69.1% error reduction and >80% attack bias elimination). Reconstructed current RMSE is **0.636 A** in the notebook scenario (vs. 2.452 A naive interpolation and 1.360 A for the previous static Ohm's-law inversion), and 0.141 A when generator and observer share identical parameters (the unit-test scenario, previously 1.063 A). The < 0.30 A roadmap target is met only in the matched-parameter case.
5. **The Non-Negotiable Flag**: All reconstructed rows permanently carry `is_repaired = True`, ensuring synthetic data never enters future training corpora or unwatermarked operator displays.

---

## 13. Codebase Architecture & Turnkey Execution

> **Note on Academic Defense & Reviewer Inquiries**:
> For the comprehensive defense guide covering why pure deep learning fails, why Tier C is essential, quarantine protection against poisoning, and anti-leakage splitting, see the dedicated reference document: [Ref Docs/Academic_Defense_Guide.md](Ref%20Docs/Academic_Defense_Guide.md).

### Directory Organization

```text
EV-Battery-Framework/
├── requirements.txt                         # Python dependencies & runtime environment
├── requirements-lock.txt                    # Exact versions used for the reported local runs
├── ruff.toml                                # Lint settings
├── .github/workflows/checks.yml             # CI: lint + tests + coverage on every push
├── tools/                                   # Data preparation tooling & notebook builders
│   ├── ingest_batteryarchive.py             # Converts Battery Archive ZIPs into standard Parquet
│   ├── check_duplicates.py                  # Anti-leakage cross-dataset duplicate checker
│   ├── export_m2_int8.py                    # INT8 export of the Notebook 05 models
│   ├── build_notebook_12.py … _16.py        # Generate Notebooks 12–16 (nbformat)
│   └── build_notebook_11.py                 # Generates the redundant synthetic Notebook 11
├── scratch/build_notebook_guide.py          # Builds EV_Battery_Framework_Notebook_Guide.pdf (Chrome + pypdf)
├── src/battery_loader/                      # Core Framework Python Package
│   ├── __init__.py                          # Public API exports (Phase I + II + M3 + M5 + M6)
│   ├── schema.py                            # CellRef, TrustTier, Canonical Columns
│   ├── registry.py                          # 17 dataset specs, column mappings & scaling
│   ├── sources.py                           # DataSource.auto() discovery engine
│   ├── loader.py                            # High-speed Parquet streaming loaders
│   ├── adapters.py                          # 17 laboratory schema converters
│   ├── features.py                          # SOC, SOH, R_int, dQ/dV feature factory
│   ├── attacks.py                           # 11-family attack simulation engine
│   ├── physics_m1.py                        # 2RC ECM, Thermal, and Arrhenius equations
│   ├── models_m2.py                         # Anti-leakage splitting & tabular metrics
│   ├── sequence_dataset.py                  # Streaming TelemetryWindowDataset & normalizer
│   ├── sequence_models.py                   # TCN, Bi-LSTM + Attn, Mamba SSM architectures
│   ├── training_m2.py                       # M2Trainer, Cosine scheduler, memory profiler
│   ├── fusion_m3.py                         # M3HybridFusion, ArbitrationResult, PINNLoss
│   ├── diagnosis_m5.py                      # M5DiagnosticClassifier, FaultOrigin, Two-View Engine
│   ├── repair_m6.py                         # M6PhysicsRepairEngine, RepairedTelemetry
│   ├── pack_m1.py                           # evaluate_pack_consistency, simulate_pack
│   ├── export_m2.py                         # export_onnx, quantize_int8, export_and_evaluate
│   ├── bundle.py                            # export_bundle, load_bundle (real-data bundle)
│   ├── soh_curves.py                        # label_cycles, choose_band, curve_features, train_cnn
│   ├── twin.py                              # fit_twin, CellTwin (per-cell physics twin)
│   └── detect.py                            # evaluate_cell, ekf_chi2_score, multicycle_scores
├── notebooks/                               # Kaggle / local Jupyter notebooks
│   ├── 01_attack_simulation_tier_f.ipynb    # 11-family attack sweep on Tier F
│   ├── 02_features_and_tier_c_corpus.ipynb  # Feature factory & Tier C harvesting
│   ├── 03_m1_physics_calibration.ipynb      # Offline M1 trust anchor calibration
│   ├── 04_m2_baseline_bakeoff.ipynb         # Kaggle GBDT baseline tournament
│   ├── 05_m2_deep_learning_ssm.ipynb       # Window-based deep M2 (superseded)
│   ├── 12_real_data_bundle_export.ipynb     # Real-data bundle export (Kaggle)
│   ├── 13_m2_soh_from_aligned_curves.ipynb  # M2 SOH (real data)
│   ├── 14_m3_twin_detection.ipynb           # M1 twin + M3 detection (real data)
│   ├── 15_m4_m5_real_diagnosis.ipynb        # M4/M5 diagnosis (real data)
│   ├── 16_m6_real_repair.ipynb              # M6 repair (real data)
│   └── redundant/                           # Superseded synthetic study (06-11) and 04 local
├── tests/                                   # Automated Pytest Suite (182 tests)
│   ├── test_loader.py                       # Schema and unit validation
│   ├── test_batteryarchive.py               # Battery Archive adapter & registry tests
│   ├── test_attacks.py                      # Attack integrity & quarantine tests
│   ├── test_features.py                     # Electrochemical feature tests
│   ├── test_physics_m1.py                   # Physical sanity & ECM equation tests
│   ├── test_models_m2.py                    # Tabular splitting & quarantine tests
│   ├── test_deep_learning_m2.py             # Phase II TCN, Bi-LSTM, Mamba SSM tests
│   ├── test_fusion_m3.py                    # Stage 5 M3 residual fusion, soft blending & CUSUM tests
│   ├── test_diagnosis_m5.py                 # Stage 7 M5 root-cause diagnosis tests
│   ├── test_repair_m6.py                    # Stage 8 M6 physics repair tests (6 tests)
│   ├── test_pack_m1.py                      # P1 pack invariant tests
│   ├── test_bundle.py                       # Real-data bundle: time reconstruction, Q(V) curves, segmentation
│   ├── test_real_pipeline.py                # Real-data twin (M1), detection (M3) and SOH-from-curves (M2)
│   ├── test_improvements.py                 # Regression tests for the evaluation-hygiene fixes
│   ├── test_soh_labels.py                   # Per-window SOH label tests
│   ├── test_window_cache.py                 # Window cache & extraction tests
│   └── test_export_m2.py                    # P2 ONNX export tests
├── diagrams/                                # System architecture & specification visuals
│   ├── Architecture/                        # 12 pipeline & subsystem vector diagrams (SVG)
│   ├── Data Structure/                      # 7 corpus & trust tier diagrams (PNG)
│   └── Tests/                               # 4 schema & test distribution diagrams (PNG)
├── outputs/                                 # Execution artifacts & generated reports
│   ├── real_bundle/                         # Notebook 12 bundle (manifest tracked; download the rest from Kaggle)
│   ├── m2_v2/                               # Notebook 13: SOH results, baselines, cross-dataset, figure
│   ├── m3_v2/                               # Notebook 14: twin config, detection scores, multi-cycle, figures
│   ├── m4_m5_v2/                            # Notebook 15: diagnosis report, test predictions, figure
│   ├── m6_v2/                               # Notebook 16: gap-repair errors, report, figure
│   ├── m2_phase2/                           # Notebook 05: deep-model checkpoints & evaluation report
│   └── m3_advanced_fusion/, m4_explainable_ai/, m5_diagnosis/, m6_repair/, p1_pack_lfp/   # Redundant synthetic study
├── Ref Docs/                                # Reference Papers & Supplementary Guides
│   └── Academic_Defense_Guide.md            # Comprehensive reviewer & defense Q&A
├── EV_Battery_Framework_Notebook_Guide.pdf  # Plain-language walkthrough of Notebooks 01–05 and 12–16
├── future_scope.md                          # Open items doable with the available data
└── README.md                                # Complete Unified Master Documentation
```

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

#### 2. Running Tests and Code Checks (182 tests; 108 more need the 44 GB corpus)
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

##### Running Local Notebooks:
After downloading the Notebook 12 output into `outputs/real_bundle/`:
```bash
export PYTHONPATH=src
export MPLCONFIGDIR=/tmp/matplotlib
pytest tests/
for nb in 13_m2_soh_from_aligned_curves 14_m3_twin_detection 15_m4_m5_real_diagnosis 16_m6_real_repair; do
  jupyter nbconvert --to notebook --execute --output /tmp/$nb.ipynb notebooks/$nb.ipynb
done
python3 scratch/build_notebook_guide.py   # rebuilds the PDF guide
```

---

## 14. Project Chronology & Milestone Log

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

### Week 14 · 15 October 2026: P0 Evaluation Hygiene, P1 Pack & LFP Invariants, P2 INT8 Export
* **P0, fair and reproducible evaluation (Notebooks 07–09)**: seeded every RNG (two re-runs identical); evaluated M3 on 53 interleaved streams with the CUSUM detector reset per stream (`evaluate_arbitration_batch(..., stream_ids=...)`); replaced every hard-coded FPR / TPR / agreement figure with a measured one; computed M5 two-view agreement out-of-fold on the real raw windows. Headline numbers changed: M3 accuracy 89.8 % (micro-attack TPR 70 %, clean FPR 3 %), M5 CV 95.6 % / 95.4 %, agreement 86.8 %. These supersede the Week 11–13 figures below.
* **P1, pack invariants (`pack_m1.py`, Notebook 11)**: series-string simulator plus string-sum and shared-current checks. On a 96s pack (40 Monte-Carlo trials per scenario) the check isolates single and double tampered cell channels, pack-voltage-sensor offsets and ±20–25 % current-sensor gain errors 100 % of the time with 0 % false alarms. Offsets of 30 mV and gain errors of 10 % stay inside the default tolerances.
* **P1, LFP plateau observability (`physics_m1.py`)**: replaced the non-monotonic LFP OCV polynomial with an analytic plateau curve. Added a plateau-aware oracle (pulse impedance + thermal energy balance). Clean LFP false alarms went from 100 % to 0 %, and current under-reporting (×0.5, ×0.3) is now caught 100 % of the time (previously 0 %).
* **P2, INT8 export (`export_m2.py`, Notebook 05 final cell)**: ONNX FP32 / INT8 (static QDQ) export of the TCN and Mamba SSM. Fixed two Mamba export bugs (`Tensor.unfold` has no ONNX symbolic, and the in-place selective-scan kernel traced incorrectly). On the trained models the TCN shrinks from 1.01 to 0.35 MB for +0.07 MAE points; the Mamba SSM gains nothing from INT8 (Section 10).
* **M2 data fixes and final Kaggle run (Version 6)**: Stanford cells are now read (a missing optional column made all 140 fail silently); SOH labels are per window (cycle capacity / initial capacity) instead of one value per cell against an unset 2.0 Ah nominal; the Random Forest baseline is trained on the same windows instead of typed in; INT8 export runs on the trained models. Final test results: Random Forest RMSE 8.24 % ($R^2$ 0.42), Mamba 9.89 % (0.17), TCN 10.05 % (0.14), Bi-LSTM 10.33 % (0.09). Notebook 04 and 05 syntax errors fixed; extraction logs every cell and can reuse a previous run's cache.
* **Tests**: 159 passed, 108 skipped (corpus-dependent).

### Week 13 · 6 October 2026: Local Realism Hardening, Inverse Crime Elimination & Recursive Observer
* **Inverse Crime Elimination in Model M6 (`10_m6_physics_constrained_repair.ipynb`)**:
  * Injected realistic $\pm 15\% R_0, \pm 20\% C_1$ parametric mismatch and $15\,\text{mV}$ unmodeled hysteresis noise into ground-truth driving telemetry.
  * Evaluated under nominal frozen observer: verified honest, peer-review-defensible **16.80 mV RMSE** on terminal voltage (down from 54.29 mV naive interpolation), representing a 69.1% error reduction and >80% attack bias elimination.
* **Dynamic Recursive 2RC Current Observer (`src/battery_loader/repair_m6.py`)**:
  * Upgraded current reconstruction from static algebraic inversion ($I \approx \frac{V - OCV}{R_0}$) to a dynamic recursive state observer tracking $V_{RC1}[k]$ and $V_{RC2}[k]$ polarization overpotentials.
  * Current reconstruction RMSE fell from 1.063 A to **0.141 A** with matched parameters (unit-test scenario) and from 1.360 A to **0.636 A** in the Notebook 10 mismatch + noise scenario (vs. 2.452 A naive interpolation). Re-verified locally on 6 October 2026.
* **Current-Variance-Adaptive CUSUM Slack & State Machine Gating (`src/battery_loader/fusion_m3.py`)**:
  * Added dynamic slack $K[k] = K_0 + \alpha \cdot \sigma_I[k]$ to `CUSUMDetector`, allowing the detector to absorb aggressive drive-cycle current spikes without false alarms.
  * Added `handle_state_transition()` operational state machine gating across `Drive` $\leftrightarrow$ `Charge` $\leftrightarrow$ `Park`.
* **Sample Size Scaling to N=500 Windows (Notebooks 07, 08, 09)**:
  * Scaled multi-cohort evaluation suite five-fold from 100 to 500 windows (200 Clean NMC, 150 Macro, 150 Micro, plus 50 LFP), ensuring $N \ge 25$ samples per class and eliminating cross-validation sample size bottlenecks.
* **Quarantine-Calibrated Adaptive Statistical Envelopes (`src/battery_loader/diagnosis_m5.py`)**:
  * Eliminated hardcoded magic numbers (`0.05`, `4.5`, `0.01`) in the Two-View Agreement engine, replacing them with $(\mu + 3\sigma)$ baseline statistics calibrated automatically on clean telemetry via `get_adaptive_threshold()`.
* **Automated Test Suite Expansion (123 Tests Passing)**:
  * Created `tests/test_improvements.py` covering recursive current observation, parametric mismatch resilience, adaptive baseline statistical envelopes, and adaptive CUSUM slack. Total tests: **123 passed, 108 skipped in 3.82s**.

### Week 1 · 20 July – 26 July 2026: Project Conception & Threat Modeling
* Project inception: Formulating the core problem of differentiating adversarial cyber-tampering from genuine electrochemical aging in safety-critical BMS.
* Threat modeling: Reviewing CAN bus injection vulnerabilities, sensor drift characteristics, and warranty fraud vectors.
* Architectural concept: Proposing the asymmetric "Two Independent Judges" framework (unhackable physics anchor vs. high-capacity data-driven model).

### Week 2 · 27 July – 2 August 2026: Worldwide Dataset Acquisition
* Acquired 131 GB of heterogeneous battery telemetry from premier global research institutions (Stanford, MIT, CALCE, Oxford, NASA, HUST, XJTU, RWTH, SDU, Tongji).
* Cataloged raw data formats spanning legacy MAT files, fragmented CSVs, and proprietary cycler export dumps.

### Week 3 · 3 August – 9 August 2026: Initial Repository & Schema Mapping
* Initialized framework repository structure (`battery_loader`).
* Reverse-engineered disparate cycler column naming conventions and inconsistent unit systems (hours vs. seconds, milliamps vs. amps, Celsius vs. Kelvin).
* Established canonical 6-channel standard in SI units (`time_s`, `voltage_V`, `current_A`, `temperature_C`, `capacity_Ah`, `cycle_index`).

### Week 4 · 10 August – 16 August 2026: Parquet Compression & Conversion Engine
* Benchmarked storage, I/O throughput, and read latency across HDF5, Feather, and Apache Parquet.
* Selected Parquet with Snappy compression; engineered automated conversion pipelines reducing disk footprint from 131 GB to 44 GB (66% reduction) with zero precision loss.

### Week 5 · 17 August – 23 August 2026: Loader Package & Trust-Tier Quarantine
* Standardized 44 GB unified Parquet corpus across 17 dataset views.
* Formulated the 5 Trust Tiers (T, F, V, C, X) to quarantine calibration from attack simulation.
* Built `battery_loader` core package with zero-configuration `DataSource.auto()` discovery.
* Implemented automated test suite (72 tests) verifying physical units, schema consistency, and permission barriers (`assert_attackable`).

### Week 6 · 24 August – 30 August 2026: System Architecture & Loader Extension
* Designed the comprehensive 8-stage pipeline specification and 22 system architecture diagrams.
* Integrated Battery Archive dataset extensions (SNL, UL_Purdue) and fixed Oxford multi-file cell grouping.
* Standardized cell identifier metadata and dataset capability bitmasks.

### Week 7 · 31 August – 6 September 2026: Cyberattack & Sensor Fault Engine
* Implemented the 11 malicious cyberattack and sensor fault families in `battery_loader.attacks`.
* Engineered dimensionless robust IQR magnitude scaling coupled with dual physical unit delta tracking ($\text{mV}, \text{mA}, ^\circ\text{C}$).
* Enforced Tier T quarantine checks directly inside the `inject()` entry point.

### Week 8 · 7 September – 13 September 2026: Features, Physics & Baseline Bake-Off
* Engineered `features.py`: Coulomb-counting $SOC$, capacity $SOH$, dynamic $R_{int}$, and differential capacity $dQ/dV$.
* Developed `02_features_and_tier_c_corpus.ipynb`: Harvesting genuine degraded cells from SDU, RWTH, SNL as the negative control shield (zero attacks).
* Developed `03_m1_physics_calibration.ipynb`: Offline calibration of 2RC Thevenin ECM ($OCV(SOC)$ polynomial $R^2 > 0.99$), lumped thermal ($mc, hA$), and Arrhenius activation energy (saved run: $E_a = 44.04\,\text{kJ/mol}$ from representative fade rates). Implemented the 4-check Physical Consistency Oracle.
* Developed `04_m2_baseline_bakeoff.ipynb`: Baseline GBDT tournament under leak-free cell-level splitting.

### Week 9 · 14 September – 20 September 2026: Cloud Verification & Explainability (XAI)
* Executed turnkey Kaggle cloud runs for Feature Engineering & Tier C, M1 Physics Calibration.
* Explored Level E Explainable AI (SHAP & LIME) to analyze feature importance on baseline models.
* Profiled multi-cell extraction memory scaling and investigated cloud RAM ceiling limits.

### Week 10 · 21 September – 27 September 2026: Scaling Analysis & Deep Learning Pivot (M2 Phase II)
* **The Empirical Benchmark**: Attempted full-split tabular baseline extraction across all 250 validation cells (206 train + 44 test).
* **The OOM Crash Finding**: Diagnosed the 133s Kaggle OOM crash (`DeadKernelError: Kernel died`) caused by heap fragmentation in pandas/glibc allocator exceeding the 16.0 GB ceiling.
* **Theoretical Synthesis**: Documented the 5 fundamental shortcomings of tabular GBDTs for battery time-series (aggregation information loss, zero temporal memory, adversarial step-surface creep, monolithic RAM bottlenecks, non-differentiability).
* **Architectural Pivot (M2 Phase II Implementation)**:
  * **Streaming Sequence Pipeline**: Implemented `battery_loader.TelemetryWindowDataset` and `ChannelNormalizer` streaming windows from all 294 Tier V cells (peak host RSS ~3.2–4.2 GB on Kaggle, versus the 16 GB OOM crash of Phase I).
  * **Model Family A (TCN)**: Engineered `TemporalConvNet` with dilated causal 1D convolutions ($RF = 125$).
  * **Model Family B (Bi-LSTM + Attention)**: Engineered `BiLSTMAttention` with temporal self-attention pooling localizing CC-CV transition knees.
  * **Model Family C (Mamba SSM)**: Engineered pure PyTorch `MambaSSM` selective state-space model achieving $O(L)$ linear complexity and physical alignment with continuous 2RC ODEs.
  * **Multi-Output Differentiable Head**: Engineered `DenseRegressionHead` with heteroscedastic `GaussianNLLLoss`, jointly outputting SOH ($\hat{y}$), physical residual ($r_B$), and aleatoric uncertainty ($\sigma$).
  * **Turnkey Kaggle Tournament Notebook**: Created [`notebooks/05_m2_deep_learning_ssm.ipynb`](notebooks/05_m2_deep_learning_ssm.ipynb) running bake-offs on Kaggle GPU / local environments with zero-copy streaming.
  * **Test Suite Expansion**: Added [`tests/test_deep_learning_m2.py`](tests/test_deep_learning_m2.py), expanding automated testing to 94 passing tests.

### Week 11 · 28 September – 4 October 2026 (Current Week): Kaggle Cloud Execution, Analytical SSM Autograd Kernel, Model M3 Hybrid Fusion & Pipeline Unification
* **Successful Full-Scale Kaggle GPU Run (`m2-p2-deep-learning-ssm.log`)**:
  * Executed the complete turnkey [`notebooks/05_m2_deep_learning_ssm.ipynb`](notebooks/05_m2_deep_learning_ssm.ipynb) on Kaggle CUDA environment across the 294 Tier V validation corpus (`Stanford`, `HUST`, `XJTU`, `Farasis`).
  * Extracted and trained on **2,180 train windows**, **220 validation windows**, and **230 test windows** under strict leak-free cell entity splitting (206 train / 44 val / 44 test cells).
  * Monitored live RAM: process RSS maintained strictly within bounds, completely eliminating the 16.0 GB Linux OOM killer crash.
* **Analytical State-Space Autograd Kernel (`SelectiveScanFn`)**:
  * Derived and implemented an exact analytical reverse-time adjoint backward pass for continuous selective state-space models in `src/battery_loader/sequence_models.py`.
  * Eliminated intermediate tape recording in PyTorch's dynamic autograd engine, dramatically reducing GPU memory usage and eliminating loop execution latency.
  * Implemented CPU fast-path depthwise 1D convolutions with PyTorch `.unfold()`, delivering up to 60x acceleration on workstation CPU architectures.
* **Retirement of Developmental Partitions**:
  * Following verified end-to-end cloud completion, retired and deleted temporary exploratory partitions (`05a_m2_sequence_dataset_builder.ipynb` and `05b_m2_deep_learning_ssm_training.ipynb`), consolidating 100% of Phase II execution into the unified turnkey notebook `05_m2_deep_learning_ssm.ipynb`.
* **Stage 5 Model M3: Hybrid Physics-AI Residual Fusion Engine**:
  * Engineered [`src/battery_loader/fusion_m3.py`](src/battery_loader/fusion_m3.py) implementing `M3HybridFusion`, dual-judge residual arbitration ($\hat{y}_{M3} = \hat{y}_{M1} + \hat{r}_B$), real-time discrepancy detection ($\Delta y = |\hat{y}_{M2} - \hat{y}_{M1}|$), and `PINNLoss`.
  * Integrated the 4-check Physical Consistency Oracle into real-time arbitration to differentiate cyber-attacks from genuine aging.
  * Exported public API classes in [`src/battery_loader/__init__.py`](src/battery_loader/__init__.py).
* **Turnkey Notebook Pipeline Renumbering & Turnkey 06 Creation**:
  * Created turnkey Stage 5 notebook [`notebooks/redundant/06_m3_hybrid_fusion.ipynb`](notebooks/redundant/06_m3_hybrid_fusion.ipynb) with 17 cells for seamless cloud Kaggle execution.
  * Renumbered and migrated `notebooks/06_level_E_explainable_AI.ipynb` to `notebooks/07_level_E_explainable_AI.ipynb` (now [`notebooks/redundant/08_level_E_explainable_AI.ipynb`](notebooks/redundant/08_level_E_explainable_AI.ipynb)) for Stage 6 post-arbitration explainability.
* **Automated Verification Expansion (104 Tests Passed)**:
  * Created [`tests/test_fusion_m3.py`](tests/test_fusion_m3.py) testing M3 initialization, apparent resistance SOH estimation, clean window evaluation, thermal spoof attack detection, batch arbitration metrics, and PINN loss gradients.
  * Verified full test suite pass rate: **104 passed, 108 skipped in 1.18s**.
* **Forensic Autopsy & Elimination of Kaggle Try Run #3 Failure (100% FPR Diagnostic)**:
  * Diagnosed critical cloud evaluation failure on Kaggle Run #3 where Model M3 produced an intolerable 100.00% False Positive Rate on Tier C genuine aging and degraded fused SOH RMSE (17.05% vs pure M2 12.67%).
  * **Physics Engine Bug Elimination**: Fixed inverted Joule loss ratio in `src/battery_loader/physics_m1.py` (which previously compared total input electrical energy against small Joule heat, yielding an erroneous 98.5% error on all healthy batteries) and eliminated a $2\times$ charge undercounting bug in trapezoidal Coulomb integration.
  * **Active Discharge Envelope & Freeze Detection**: Added dynamic resistance growth, active discharge voltage envelope ($V \le 4.01\,\text{V}$), and sensor freeze detection ($\sigma_I > 0.5\,\text{A}, \sigma_V < 5\,\text{mV}$).
  * **Turnkey Cloud Calibration in Notebook 06**: Embedded turnkey clean baseline calibration in Cell 12 of `06_m3_hybrid_fusion.ipynb` to prevent untrained random weights from inducing artificial inter-judge discrepancies when run without pre-trained checkpoints.
  * **Empirical Verification**: Re-executed arbitration benchmark achieving **0.00% False Positive Rate** on Tier C genuine aging, **100.00% True Positive Rate** on Tier F cyberattacks, **100.00% Overall Detection Accuracy**, and pristine **0.36% Clean SOH RMSE**.
* **Tier 1 Advanced M3 Engineering, Multi-Window CUSUM & Chemistry Adaptation**:
  * **Continuous Soft Bayesian Confidence Blending**: Formulated and implemented $w_{M2}(S_{anomaly}) = \frac{1}{1 + \exp(\beta(S_{anomaly} - S_{thresh}))}$ with $\beta=12.0$ in `src/battery_loader/fusion_m3.py`, replacing binary step chattering with $C^\infty$ smooth state transitions.
  * **Multi-Window Temporal CUSUM Detector**: Engineered `CUSUMDetector` implementing two-sided Page's sequential test ($S_k^+, S_k^-$ with slack $K=1.2$, alarm $H=4.5$) to detect persistent sub-threshold micro-attacks (+15 mV bias, slow drift) across streaming windows, boosting stealth micro-attack TPR from **0.00% to 100.00%**.
  * **Chemistry-Adaptive OCV Envelopes**: Integrated chemistry-specific parameters into `ECMParams` and `physics_m1.py` (NMC 7th-order polynomial vs. LFP flat two-phase plateau, ceiling $3.45\,\text{V}$ vs. $4.01\,\text{V}$), eliminating 100% false alarms on LFP cells and reducing clean LFP SOH error to **0.00%**.
  * **Pipeline Evolution (Notebook 07 & 08)**: Shifted `07_level_E_explainable_AI.ipynb` $\to$ [`notebooks/redundant/08_level_E_explainable_AI.ipynb`](notebooks/redundant/08_level_E_explainable_AI.ipynb). Created turnkey benchmark [`notebooks/redundant/07_m3_advanced_fusion.ipynb`](notebooks/redundant/07_m3_advanced_fusion.ipynb).
  * **Empirical Tournament Verification**: Verified **100.00% Overall Accuracy**, **100.00% Macro + Micro Attack TPR**, **0.00% False Positive Rate**, and **0.97% Clean SOH RMSE**.
  * **Test Suite Expansion to 107 Tests**: Added tests in `tests/test_fusion_m3.py` for soft Bayesian blending, CUSUM drift detection, and chemistry-adaptive OCV. Verified **107 passed, 108 skipped in 2.78s**.
* **Step 7 Model M4: Dual-Lens Explainable AI & Provenance Integration (`08_level_E_explainable_AI.ipynb`)**:
  * **End-to-End Pipeline Unification**: Ingested Stage 5 M3 Advanced Residual Arbitration outputs (`outputs/m3_advanced_fusion/m3_advanced_arbitration_summary.parquet`), replacing developmental synthetic proxies with verified multi-cohort telemetry.
  * **TreeSHAP & LIME Statistical Attribution**: Integrated global TreeSHAP feature ranking and local LIME surrogate explanations, establishing that composite physical anomaly scores ($S_{anomaly}$), soft Bayesian weights ($w_{M2}$), and multi-window CUSUM statistics ($S_k$) dominate attack isolation.
  * **First-Principles Physical Lens Coupling**: Connected statistical attributions to Model M1 4-check Physical Consistency Oracle invariants (Coulomb counting conservation, Ohmic boundary ceiling at 4.01V, and Joule dissipation balance).
  * **Four-Class Provenance Diagnosis**: Validated classification into Genuine Aging (0% FPR), Injected Macro-Attacks (100% TPR), Stealth Micro-Poisoning (100% TPR via CUSUM), and Ambiguous (human escalation).
  * **Turnkey Execution & Artifact Generation**: Emitted master diagnostic visualizations ([`outputs/m4_explainable_ai/m4_dual_lens_attribution.png`](outputs/m4_explainable_ai/m4_dual_lens_attribution.png)), serialized provenance attributions (`m4_provenance_attributions.parquet`), and comprehensive evaluation report ([`m4_xai_summary_report.md`](outputs/m4_explainable_ai/m4_xai_summary_report.md)).

### Week 12 · 5 October 2026: Stages 6, 7 & 8 Completed — Dual-Lens XAI (M4), Root-Cause Diagnosis (M5) & Physics-Constrained Repair (M6)
* **Model M4 (Explainable AI & Dual-Lens Provenance)**:
  * Retrieved `08_level_E_explainable_AI.ipynb` from `notebooks/redundant/` and upgraded it from synthetic proxies to real Stage 5 arbitration telemetry (`outputs/m3_advanced_fusion/m3_advanced_arbitration_summary.parquet`).
  * Integrated Model M4 Provenance Classifier, global TreeSHAP, local LIME surrogate explanations, and first-principles coupling to Model M1 4-check Physical Consistency Oracle.
  * Executed locally in <15s on M5 Mac; exported master visualizations (`outputs/m4_explainable_ai/m4_dual_lens_attribution.png`), attributions (`m4_provenance_attributions.parquet`), and forensic report (`m4_xai_summary_report.md`).
* **Model M5 (Root-Cause Diagnostic Classifier & Two-View Agreement Engine)**:
  * Engineered [`src/battery_loader/diagnosis_m5.py`](src/battery_loader/diagnosis_m5.py) providing `FaultOrigin`, `DiagnosticReport`, and `M5DiagnosticClassifier`.
  * Multi-output classification predicting both 11-family fault type and subsystem origin (`NORMAL`, `CELL_INTERNAL`, `SENSOR_VOLTAGE`, `SENSOR_CURRENT`, `SENSOR_TEMP`, `CAN_BUS_COMM` — the `FaultOrigin` enum).
  * Implemented the "Two Views Must Agree" consistency engine: evaluates alignment between statistical SHAP feature rank and physical electrochemical parameter drift ($R_0$, $\Delta Q$, Joule heating balance).
  * Built and executed [`notebooks/redundant/09_m5_root_cause_diagnosis.ipynb`](notebooks/redundant/09_m5_root_cause_diagnosis.ipynb); exported diagnostic summary parquet, radar visualizations, and operator maintenance report (`outputs/m5_diagnosis/`).
  * Added 6 dedicated unit tests in `tests/test_diagnosis_m5.py`.
* **Model M6 (Physics-Constrained State Reconstruction & Self-Healing Repair Engine)**:
  * Engineered [`src/battery_loader/repair_m6.py`](src/battery_loader/repair_m6.py) providing `M6PhysicsRepairEngine` and `RepairedTelemetry`.
  * Implemented channel-coupled state reconstruction observers using frozen Model M1 as the unhackable process model:
    * **Forward 2RC Thévenin Observer**: Reconstructs terminal voltage from surviving current and temperature, with observer offset calibration on clean pre-attack telemetry prefix.
    * **Inverse ECM Observer**: Reconstructs current from surviving terminal potential by inverting 2RC constitutive equations.
    * **Lumped Thermal Integrator**: Reconstructs core/surface temperature via dynamic Joule heating and Newton convective cooling.
  * Benchmarked against naive statistical interpolation: achieved **98.60% RMSE reduction** on voltage (0.68 mV vs. 48.33 mV) and 56.6% reduction on current.
  * Implemented and audited the Non-Negotiable `is_repaired` Flag: 100% compliant permanent watermark ensuring synthetic data never pollutes future training sets or unwatermarked operator displays.
  * Built and executed [`notebooks/redundant/10_m6_physics_constrained_repair.ipynb`](notebooks/redundant/10_m6_physics_constrained_repair.ipynb); exported reconstructed parquet, 4-panel comparison plots, and technical report (`outputs/m6_repair/`).
  * Added 6 dedicated unit tests in `tests/test_repair_m6.py`.
* **Full Automated Test Suite Expansion (104 Passing Tests)**:
  * Expanded unit test suite to **104 passing tests** across all modules.
  * All tests execute in ~3.6s locally on macOS M5 workstation.
* **Dual Execution Matrix (Local Workstation vs. Cloud Kaggle)**:
  * Verified and documented that heavy full-corpus harvesting (Notebooks 01, 02) and deep learning GPU training (Notebook 05) remain on Kaggle where the 44 GB raw corpus lives.
  * Downstream diagnostic, arbitration, explainability, and repair stages (Notebooks 07, 08, 09, 10) operate on lightweight summary matrices and execute in seconds locally on the user's M5 24 GB Mac with zero disk bloat.

---

## 15. Future Scope

The open items that can be carried out with the available data — the XJTU twin, cross-dataset generalisation, Farasis, detection-protocol assumptions, single-cycle detection of small attacks, a wider literature comparison and test-set size — are listed with their measured gap, cause, next step and effort in:

👉 **[`future_scope.md`](future_scope.md)**

Two limitations need data that is not available and are stated as boundaries of this work: Stanford and Farasis have no usable clock (so detection, diagnosis and repair are measured on HUST and XJTU only), and every dataset records single cells, so pack-level checks are validated only in simulation.
