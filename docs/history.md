# Project history (superseded)

These sections are the project's earlier exploratory documentation, moved out of the README. They describe a synthetic attack simulator, early model bake-offs and design ideas that the paper does **not** rely on. Several statements here are superseded or were never measured on real data, for example the number of attack families (seven in the paper), the claim of an "un-hackable" anchor, and thermal-runaway consequences. The paper's results are in Section 0 of the [README](../README.md) and in `paper/`.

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
│ 1. Ingestion  │ Canonical Telemetry Standardization      │ 46.83 GB Parquet, SI units (V, A, °C, s, Ah)   │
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

The framework unifies **17 experimental dataset views** comprising **46.83 GB of compressed Parquet data** (converted from 131 GB of raw laboratory formats across CSV, MAT, and pickle files). 

```
                               46.83 GB UNIFIED BATTERY CORPUS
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

