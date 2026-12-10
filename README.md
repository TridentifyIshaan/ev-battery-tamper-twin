# ev-battery-tamper-twin: open-loop twins for tampered battery telemetry

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 224 Passed](https://img.shields.io/badge/tests-224%20passed-brightgreen.svg)]()
[![Corpus: 46.83 GB Parquet](https://img.shields.io/badge/corpus-46.83%20GB%20Parquet-orange.svg)]()
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24853364.svg)](https://doi.org/10.5281/zenodo.24853364)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Detecting, diagnosing and repairing tampered battery telemetry with per-cell open-loop twins and data-driven state-of-health estimation, measured on real recordings from 391 cells.**

> **Start here: [Section 0](#0-real-data-framework-final-results)** gives the paper's results and the notebook or script behind each table. The paper is a LaTeX source in [`paper/`](paper/README.md).


> **Cite:** I. Rastogi, V. Dwivedi and V. Nehra, *ev-battery-tamper-twin* (v1.1.1), Zenodo, 2026, doi: [10.5281/zenodo.24853364](https://doi.org/10.5281/zenodo.24853364). See also [`CITATION.cff`](CITATION.cff).

---

## Table of Contents
0. [Real-Data Framework (Final Results)](#0-real-data-framework-final-results)
1. [Repository Structure](#1-repository-structure)
2. [Data Sources and Conversion](#2-data-sources-and-conversion)
3. [Running the Code](#3-running-the-code)
4. [Future Scope](#4-future-scope)

The project's earlier exploratory work (synthetic attack simulator, tabular and deep-learning bake-offs, the first hybrid fusion) is kept for the record in [`docs/history.md`](docs/history.md). It is superseded by Section 0 and the paper, and its claims are not results of the paper.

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

## 1. Repository Structure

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
├── docs/history.md                          # Superseded exploratory work, kept for the record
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
│   ├── attacks.py                           # Attack and sensor-fault generators (the paper uses seven families)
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
├── tests/                                   # Step 10: Automated Verification (224 tests in CI)
│   ├── test_loader.py                       # Schema, SI units, and streaming validation
│   ├── test_batteryarchive.py               # Battery Archive adapters and registry verification
│   ├── test_attacks.py                      # Attack generators & Tier T quarantine assertions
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

The tree above gives each file's role. The final pipeline is `bundle.py` → `soh_curves.py` (M2) → `twin.py` + `detect.py` (M1, M3) → Notebooks 15–16 (M4/M5, M6), with the shared loader, schema and attack code underneath. Notebooks 17–49 re-check and extend it, and `paper/export_figures.py` turns their outputs into the paper's figures and tables.

---

## 2. Data Sources and Conversion

The paper uses ten datasets (Table III of the paper, 391 cells). None of the raw data is redistributed here: download each from its source, convert it into the Parquet layout under `Datasets/` that `src/battery_loader/registry.py` expects (the `cell_glob` column below), then run the export notebooks on Kaggle or locally to build the bundles in `outputs/real_bundle*/`.

| Dataset (paper) | Source | Licence on the source page | Layout under `Datasets/` (`cell_glob` in `registry.py`) | Conversion |
| :--- | :--- | :--- | :--- | :--- |
| Stanford (Severson et al.) | https://data.matr.io/1/ | CC BY 4.0 (data.matr.io: "All data is released under CC BY 4"); the project page asks users to cite Severson et al., Nature Energy 4 (2019) 383-391 | `Stanford/*/*/cycles_interpolated.parquet` | (a) |
| HUST | doi:10.17632/nsc7hnsg4s.2 | CC BY 4.0 (Mendeley Data page) | `HUST/*/data.parquet` | `python tools/convert_hust.py --raw <folder of *.pkl> --out .` |
| XJTU | doi:10.5281/zenodo.10963339 | CC BY 4.0 (Zenodo record) | `XJTU/Batch-*/*/data.parquet` | `python tools/convert_xjtu.py --raw <extracted Battery Dataset folder> --out .` |
| Farasis | Zhang et al., doi:10.5281/zenodo.17654407 (Zenodo record of the authors) | CC BY 4.0; the record asks users to cite Zhang et al., Nature 650 (2026) 110-115, doi:10.1038/s41586-025-09951-7 | `Farasis/raw_data/*/*.parquet` | (a) |
| SDU | Wang, Gao and Tian, Shandong University, doi:10.5281/zenodo.14859405 (Zenodo record of the authors; NMC(532)/graphite Lishen LR1865SZ cells) | CC BY 4.0; the record supplements Wang et al., Cell Rep. Phys. Sci. 6 (2025) 102657, doi:10.1016/j.xcrp.2025.102657 | `SDU/*_phase/*.parquet` | (a) |
| RWTH | doi:10.18154/RWTH-2021-04545 | CC BY 4.0 (licence section of Content_RWTH-2021-04545.pdf on the record) | `RWTH-2021-04545_818642/Rohdaten/*.parquet` | (a) |
| SNL, UL-Purdue | https://batteryarchive.org | No licence stated (b). Battery Archive asks that publications cite the article behind each study and Battery Archive as the download source: SNL, Preger et al., J. Electrochem. Soc. 167 (2020) 120532; UL-Purdue (NCA 18650 and pouch cells, not LFP), Juarez-Robles et al., J. Electrochem. Soc. 167 (2020) 160510 and 168 (2021) 110501. UL's own Zenodo copies of the UL-Purdue data (doi:10.5281/zenodo.7658812 and per-cell pouch records) are access-restricted and state no licence | `BatteryArchive/<source>/*/timeseries.parquet` | `python tools/ingest_batteryarchive.py --zips <folder of downloaded zips> --out .` |
| Onori UDDS | OSF project qsabn, reached through the view-only link given in Data Brief 41 (2022) 107995 | CC BY 4.0 (licence set on the OSF project) | none | Notebook 42 downloads the 92 processed `.mat` files itself (`tools/build_notebook_42.py`) |
| NASA random usage | NASA PCoE data repository, data set 11 | U.S. Government work (catalog.data.gov entry); the repository asks publications to acknowledge it and the data donors, and lists Bole, Kulkarni and Daigle, PHM 2014, as the publication to cite | `NASA/11. Randomized Battery Usage Data Set/*/data/Matlab/*/steps.parquet` | (a) |

Other folders of the corpus: CALCE (calce.umd.edu/battery-data: the site asks users to cite the CALCE articles that describe each test, for the INR18650-20R OCV and dynamic data Zheng et al., Appl. Energy 183 (2016), Xing et al., Appl. Energy 113 (2014) and He et al., Int. J. Electr. Power Energy Syst. 62 (2014), but states no licence; an IEEE DataPort record of the CS2 cells, doi:10.21227/w9rg-7173, carries CC BY 4.0, but it was uploaded by a third party and covers that copy only), Oxford Battery Degradation Dataset 1 (ORA, ODC ODbL), CALB, NAion, ZNion (BatteryLife_Raw, doi:10.5281/zenodo.17960956, CC BY 4.0), ISU-ILCC (Iowa State University and Iowa Lakes Community College, doi:10.25380/iastate.22582234, CC BY 4.0), Tongji (doi:10.5281/zenodo.6405084, CC BY 4.0). Licences were read from each source page in December 2026 and rechecked on 9 December 2026. The converted corpus is on Kaggle (https://www.kaggle.com/datasets/ishaanfinity/ev-battery, 46.83 GB); converted files keep the licences of their sources. The Kaggle copy also holds datasets whose source states no licence (marked (b)) and CALCE, whose own site asks for citation but states no licence; for these, the original source is authoritative, so check its terms before reuse and cite it.

(a) For these datasets the raw-to-Parquet conversion was a one-off step done before this repository existed, and its scripts were not kept; HUST and XJTU, the two datasets behind the detection results, now have converters (`tools/convert_hust.py`, `tools/convert_xjtu.py`, tested on synthetic files in `tests/test_converters.py`; their `--compare` option checks the output against an existing corpus copy). In every case, columns are kept with their source names and units, and `registry.py` maps them to the canonical schema (`time_s`, `voltage_V`, `current_A`, `temperature_C`, `capacity_Ah`, `cycle_index`). Check each source's licence before redistributing converted files.

(b) No licence is stated on the source page, only a request to cite the articles; check the source's terms before reusing or redistributing these files.

**Bundles.** The export notebooks turn the corpus into the bundles every analysis reads: Notebook 12 (`outputs/real_bundle/`), Notebook 21 (`outputs/real_bundle_runs/`) and Notebook 42 (`outputs/real_bundle_long/`, `real_bundle_tierc_life/`, `real_bundle_drive/`). Each bundle's `manifest.json` is tracked and lists its cells, splits and audit. SHA-256 of the bundles used for the paper:

| Bundle | `streams.parquet` | `cycles.parquet` | `curves.npz` |
| :--- | :--- | :--- | :--- |
| `real_bundle` | `fb937671d5c877d224619aa2a094358be70adcfb13b429001c0a648a25fce5b3` | `b00b5b66fce4599811f99d3a47241a463ad08285b45b2c273c2cb9eb1af037e3` | `e0c492630babc5a1bc7e9f3433e57014a459639b2cdc9dacfa924be62f1847d1` |
| `real_bundle_runs` | `0529d09accb2544a6c74064bb132d2d3aab1b4e90853222ff7a59dce93ada1bb` | `bdc90e8d7c3429109821242ef13d219db3a5fae88c97d8a9113119c9a2f06d51` | `c90dbf018b2946fafa430aa112ed0960c386a4e912efd6bb1319f8d89ebf467e` |
| `real_bundle_long` | `176087d39d1ee6e5eeaad89e844cd8ce179ca93e2904479d1a193db60fe9721f` | `e65b0e83fb3da085d743f27fff0c92ccfd6e6b176b3d4ff4d7a267c497e50f93` | `413de35068b7604ead1c1260921649f5faeea55784cfab9b388171d7d37801b7` |
| `real_bundle_tierc_life` | `0bee70bff52cd2b523702b3db505aad3f06336d46069507b681e627e1593a025` | `aa6485e978ab6e5fb2b2b22647ed9c8fea67b2a3cd4d9e0d95ca03cd8e19a571` | `2071e65c3d07b4c3deb7b1cf5d8296bafbf922654fe8c02bc1c0ba10e3104b40` |
| `real_bundle_drive` | `f15ec56ddcc65dd34e89b2296a046076286d1b81391e753815900e02ae1cc867` | `d0efe415266019af8401ccccfc641116dc903cd7adb981c0cebf978a39e30b9f` | `9578b2e112de3e72ab7e69d22dbbe1dfdaa37aa739681e84861d61ce4f197bca` |

```bash
shasum -a 256 outputs/real_bundle*/{streams.parquet,cycles.parquet,curves.npz}
```

---

## 3. Running the Code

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

#### 2. Running Tests and Code Checks (224 tests in CI; about 109 more are skipped without the 46.83 GB corpus)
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
| **`12_real_data_bundle_export.ipynb`** | Cloud (Kaggle CPU) | 46.83 GB corpus; writes the 205 MB bundle | ~17 min |
| **`13_m2_soh_from_aligned_curves.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | minutes |
| **`14_m3_twin_detection.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | tens of minutes |
| **`15_m4_m5_real_diagnosis.ipynb`** | **Local / Workstation** | `outputs/m3_v2/` from Notebook 14 | minutes |
| **`16_m6_real_repair.ipynb`** | **Local / Workstation** | `outputs/real_bundle/` | minutes |
| **`17_robustness_and_runtime.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_v2/`, `outputs/m2_v2/` | about 35 min |
| **`18_paper_figures.ipynb`** | **Local / Workstation** | outputs of Notebooks 13–17 | minutes |
| **`19_detection_without_known_onset.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_v2/` | about 5 min |
| **`20_persistent_attack_and_refit.ipynb`** | **Local / Workstation** | `outputs/real_bundle/`, `outputs/m3_onset/` | minutes |
| **`21_consecutive_cycle_bundle_export.ipynb`** | Cloud (Kaggle CPU) | 46.83 GB corpus; writes `real_bundle_runs` | about 30 min |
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
python3 paper/export_figures.py
(cd paper && for f in supplement main supplement; do tectonic --keep-intermediates $f.tex; done)
```

---

## 4. Future Scope

The open items that can be carried out with the available data (the XJTU twin, cross-dataset generalisation, Farasis, adaptive attackers, cross-cell consistency, detection delay, a wider literature comparison) are listed with their measured gap, cause, next step and effort in:

👉 **[`future_scope.md`](future_scope.md)**

Two limitations need data that is not available and are stated as boundaries of this work: Stanford and Farasis have no usable clock (so detection, diagnosis and repair are measured on HUST and XJTU only), and every dataset records single cells, so pack-level checks are validated only in simulation.
