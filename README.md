# EV-Battery-Framework: Secure & Explainable Predictive Intelligence for Electric Vehicles

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 224 Passed](https://img.shields.io/badge/tests-224%20passed-brightgreen.svg)]()
[![Corpus: 44GB Parquet](https://img.shields.io/badge/corpus-44GB%20Parquet-orange.svg)]()
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24819508.svg)](https://doi.org/10.5281/zenodo.24819508)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Detecting, diagnosing and repairing tampered battery telemetry with per-cell open-loop twins and data-driven state-of-health estimation, measured on real recordings from 391 cells.**

> **Start here: [Section 0](#0-real-data-framework-final-results)** gives the paper's results and the notebook or script behind each table. The paper is a LaTeX source in [`paper/`](paper/README.md). Sections 1–8 and 13 cover the repository, data, attack simulator, features and how to run everything; Sections 9–12 summarise superseded work, and [`future_scope.md`](future_scope.md) lists the open items.


> **Cite:** I. Rastogi, V. Dwivedi and V. Nehra, *ev-battery-tamper-twin* (v1.0.1), Zenodo, 2026, doi: [10.5281/zenodo.24822230](https://doi.org/10.5281/zenodo.24822230). All versions: [10.5281/zenodo.24819508](https://doi.org/10.5281/zenodo.24819508). See also [`CITATION.cff`](CITATION.cff).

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
14. [Future Scope](#14-future-scope)

---

## 0. Real-Data Framework (Final Results)

These are the results of the paper (`paper/main.pdf`, supplement `paper/supplement.pdf`), measured on real recordings from 391 cells. Every number comes from the saved outputs under `outputs/`, and `python3 paper/export_figures.py` rebuilds every table and figure from them. The cell split is fixed (seed 42); model choices, voltage windows and alarm thresholds are made on training and validation cells only, and test cells are scored once. Detection is evaluated **without a known onset on consecutive cycles**, with every detector at **1 % false alarms on clean validation cycles**.

### 0.1 Pipeline

| Step | Notebook / script | Output | Paper |
| :--- | :--- | :--- | :--- |
| Data bundles (stored cycles; consecutive runs; long runs, full-life Tier C and drive cycles) | [12](notebooks/12_real_data_bundle_export.ipynb), [21](notebooks/21_consecutive_cycle_bundle_export.ipynb), [42](notebooks/42_long_runs_and_drive_cycle_export.ipynb) (Kaggle) | `outputs/real_bundle*/` (manifests tracked; data rebuilt from the original sources) | Table III |
| **M2** SoH from partial voltage-aligned curves | [13](notebooks/13_m2_soh_from_aligned_curves.ipynb) | `outputs/m2_v2/` | Table IV |
| EKF noise grid against the open-loop twin | [43](notebooks/43_ekf_noise_sweep.ipynb) | `outputs/m3_ekf_sweep/` | Table V, Fig. 2 |
| **M1 + M3** per-cell twin, SoC check, repeat check, fused under one budget | [45](notebooks/45_fused_detector.ipynb), [46](notebooks/46_primary_evaluation.ipynb) | `outputs/m3_fused/`, `outputs/m3_primary/` | Tables VI, XI |
| Drive-cycle ageing (Onori UDDS) | [47](notebooks/47_drive_cycle_evaluation.ipynb) | `outputs/m3_drive/` | Table VII |
| Slow drift and full-life refit | [48](notebooks/48_long_drift_and_full_life_refit.ipynb) | `outputs/m3_long/` | Tables VIII, IX |
| **M5 + M6** onset-free diagnosis and repair; adaptive attacker | [49](notebooks/49_onset_free_diagnosis_repair_adaptive.ipynb) | `outputs/m5_m6_onset_free/` | Table X |
| Simulated six-cell strings | [27](notebooks/27_cross_cell_consistency.ipynb) | `outputs/m3_string/` | Table XII |
| White-box attacker on cells and strings, noisy replays, load-matched history, twin validity, fused SoH gate, anchor over full life, SoH-aware thresholds | `tools/whitebox_attacker.py`, `whitebox_string.py`, `soh_aware_thresholds.py`, `noisy_replay_checks.py`, `load_matched_history.py`, `twin_validity.py`, `soh_gate_fused.py`, `anchor_life_analysis.py` | `outputs/m3_whitebox/` and siblings | Supplement S9 to S12 |

Library code is in `src/battery_loader/` (`bundle.py`, `soh_curves.py`, `twin.py`, `detect.py`, `fused.py`, `baselines.py`). Notebooks not listed here re-check or extend these steps and feed the supplement.

### 0.2 M2: SoH estimation (43 held-out test cells, Table IV)

| Dataset | Selected model | Test cells | Test cycles | RMSE (95 % CI, cell bootstrap) | RMSE over 5 seeds | MAE | R² | ICA baseline RMSE (R²) | 1D CNN RMSE (R²) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stanford | Gradient boosting | 20 | 15,280 | **1.44 %** (0.53–2.34) | 1.42 ± 0.03 | 0.71 % | **0.970** | 2.21 % (0.93) | 2.02 % (0.94) |
| HUST | Gradient boosting | 13 | 25,998 | **1.20 %** (0.74–1.54) | 1.21 ± 0.01 | 0.89 % | **0.974** | 2.31 % (0.91) | 1.37 % (0.97) |
| XJTU | Gradient boosting | 4 | 1,506 | **0.71 %** (0.39–0.93) | 0.71 ± 0.00 | 0.57 % | **0.984** | 2.14 % (0.86) | 1.32 % (0.95) |
| Farasis | 1D CNN | 6 | 4,273 | 3.42 % (0.83–7.78) | 3.21 ± 0.23 | 2.49 % | 0.672 | 7.51 % (−0.58) | 3.42 % (0.67) |
| **All test cells** | | 43 | 47,057 | **1.60 %** (1.02–2.12) | | 0.97 % | **0.958** | | |

Gradient boosting on the curve features roughly halves the ICA baseline's error. Training on one dataset and testing on another gives 10 to 29 % error, so the estimator needs training data from the protocol and load it will see.

### 0.3 Which channel a closed-loop observer trusts (Table V, Fig. 2)

An EKF and the open-loop twin share the identical per-cell model. Across a 6 × 6 noise grid on HUST cells, the setting with the best state-of-charge accuracy detects current attacks (AUC 0.95) but misses voltage biases (0.59); the default high-gain setting absorbs current attacks (0.58); no setting matches the open-loop twin on both (0.99 and 0.98). Proposition 1 in the paper explains the current-channel case.

### 0.4 Fused detection without a known onset (Tables VI, VII, XI)

The twin, an open-loop charge-consistency (SoC) check and an archive repeat check are fused so that their union raises 1 % false alarms on clean validation cycles. Mean AUC over every attack:

| Held-out cells | Attack at start / random onset / earlier cycle | Replays |
| :--- | :---: | :---: |
| HUST (13 cells) | 1.00 / 0.96 / 1.00 | 0.89 |
| Onori UDDS drive cycles (7) | 0.99 / 0.95 / 1.00 | 0.94 |
| XJTU (4), sharp end-of-discharge knee | 0.70 / 0.62 / 0.71 | 0.91 |
| NASA randomized usage (28) | 0.52 / 0.50 / 0.53 | 0.95 |

False alarms on 60 genuinely aged, never-attacked control cells: RWTH 0 %, SNL LFP 3.3 %, UL-Purdue 1.4 %, but 15.4 % on the SDU cells, concentrated in one test protocol rather than in late life (thresholds that rise with SoH do not remove them; supplement S12).

### 0.5 Diagnosis and repair (Table X)

Alarmed attacks are attributed to their family with 95.8 % accuracy without a known onset. The repair chosen by the diagnosis cuts the voltage error of a bias from 25.0 to 2.2 mV and of a drift from 28.9 to 4.1 mV; a frozen voltage is replaced by the twin prediction (537 → 59 mV).

### 0.6 Limits

Detection is weak on cells with a sharp end-of-discharge knee (XJTU) and at chance under randomized usage. A replay with about 0.5 mV of added noise, an attacker who fits both the twin and the charge lookup (unless an independent pack-voltage sensor is present, which catches it on every cycle on simulated strings), and a drift at the rate of genuine ageing escape. All attacks are injected in software. Details and the supporting analyses are in the supplement.

Earlier exploratory results (stored-cycle protocol, known onset, Notebooks 14 to 26) are kept in the git history and summarised in the supplement.

## 1. Repository Structure & Sequential File Execution Guide

The codebase is organized as an end-to-end cyber-physical battery intelligence pipeline. Data flows sequentially from raw multi-lab ingestion through trust-tier quarantine gating (enforced in code), physical anchor calibration, adversarial simulation, state-space sequence modeling, explainability, and automated verification.

### Repository Tree Organization

```text
ev-battery-tamper-twin/
├── requirements.txt                         # Step 0: Python dependencies & runtime environment
├── requirements-lock.txt                    # Exact versions used for the reported local runs
├── ruff.toml                                # Lint settings
├── .github/workflows/checks.yml             # CI: lint + tests + coverage on every push
├── tools/                                   # Step 0: Data preparation tooling & notebook builders
│   ├── ingest_batteryarchive.py             # Converts Battery Archive ZIPs into standard Parquet
│   ├── check_duplicates.py                  # Anti-leakage cross-dataset duplicate checker
│   └── build_notebook_12.py … _26.py        # Generate Notebooks 12–26 (nbformat)
├── paper/                                   # Research paper (IEEE, LaTeX; build with Tectonic)
│   ├── main.tex, main.pdf                   # Source and current build
│   ├── export_figures.py                    # Copies plots, draws diagrams, writes tables from outputs/
│   ├── diagrams.py                          # SVG of Fig. 1 and Supplementary Fig. S1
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
│   ├── m3_baselines/                        # Notebook 23: stronger detection baselines
│   ├── m3_theory/                           # Notebook 24: EKF absorption check
│   ├── m2_gate/                             # Notebook 25: trust-aware SOH
├── future_scope.md                          # Open items doable with the available data (gap, cause, next step, effort)
├── LICENSE, LICENSE-results.md               # MIT (code); CC BY 4.0 (saved results and figures)
├── CITATION.cff, .zenodo.json               # How to cite; Zenodo archive metadata
└── README.md                                # Complete unified project master documentation
```

### Files in Order of Use

The tree above gives each file's role. The final pipeline is `bundle.py` → `soh_curves.py` (M2) → `twin.py` + `detect.py` (M1, M3) → Notebooks 15–16 (M4/M5, M6), with the shared loader, schema and attack code underneath. Notebooks 17–26 re-check and extend it (Sections 0.6–0.7), and `paper/export_figures.py` turns their outputs into the paper's figures and tables.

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

> The eight stages are unchanged; Stages 3–8 are realised on real data by the notebooks and scripts of Section 0.1.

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

> **How the final twin relates to this rule.** The per-cell twin (Section 0.4) is refitted from the cell's own two previous cycles, which are assumed trusted. That is what lets it follow genuine ageing (Tier C false alarms 0–1.4 %), but an attack already present in those cycles would be absorbed into the twin. Anchoring the twin to an earlier verified window, and testing slow poisoning across cycles, is listed in [`future_scope.md`](future_scope.md) (item 4).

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

Model M1 was calibrated offline in Notebook 03 (removed; superseded by the per-cell twin of Notebook 14, still in the git history) using 76 quarantined cells from Tier T (`CALCE_OCV`, `Oxford`, `CALB`, `NASA_AGING`).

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

> **Superseded** (removed; still in the git history). Notebook 04 trained Random Forest (plus LightGBM / XGBoost when installed) on per-window statistics of the Tier V cells; scaled to all cells on Kaggle it ran out of memory. The final M2 is Notebook 13 ([Section 0.2](#0-real-data-framework-final-results)).

## 10. Model M2 Phase II: Deep Learning & State-Space Models

> **Superseded** (removed; still in the git history). Notebook 05 trained a TCN, a Bi-LSTM with attention and a Mamba state-space model on 512-sample windows. In the final Kaggle run (16 October 2026) the best network reached RMSE 9.89 % (R² 0.17) and a Random Forest on the same windows 8.24 % (R² 0.42). Its fixed cell split (seed 42; 206 / 44 / 44 Tier V cells) is still used by every later notebook.

## 11. Model M3: Hybrid Physics-AI Fusion & Dual-Judge Arbitration

> **Superseded.** Notebooks 06–07 (removed; still in the git history) fused the laboratory-calibrated M1 with a data-driven M2 on synthetic drives. Checked on real windows, the design did not transfer (53 % / 14 % detection at 7 % false alarms), and it was replaced by the per-cell twin ([Section 0.3](#0-real-data-framework-final-results)).

## 12. Model M4, M5 & M6: Explainability, Diagnosis & State Reconstruction

> **Superseded.** Notebooks 08–10 (removed; still in the git history) explained, diagnosed and repaired alarms on synthetic data. The final M4/M5 and M6 are Notebooks 15–16 ([Sections 0.4–0.5](#0-real-data-framework-final-results)).

---

## 13. Codebase Architecture & Turnkey Execution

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
ruff check src tests tools paper                                   # settings in ruff.toml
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

## 14. Future Scope

The open items that can be carried out with the available data (the XJTU twin, cross-dataset generalisation, Farasis, adaptive attackers, cross-cell consistency, detection delay, a wider literature comparison) are listed with their measured gap, cause, next step and effort in:

👉 **[`future_scope.md`](future_scope.md)**

Two limitations need data that is not available and are stated as boundaries of this work: Stanford and Farasis have no usable clock (so detection, diagnosis and repair are measured on HUST and XJTU only), and every dataset records single cells, so pack-level checks are validated only in simulation.
