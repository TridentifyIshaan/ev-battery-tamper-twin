# System Architecture

*A Secure and Explainable AI Framework for Intelligent Battery Diagnostics and Predictive
Analytics in Electric Vehicles*

Revision 2 — supersedes the dataset-first plan in the original research proposal. This
document is the reference for what we are building; [DATASETS.md](DATASETS.md) maps the data
onto it.

---

## 1. The core idea

Existing AI-driven BMS work has a structural weakness: **the model that detects the fault is
trained on the same data stream the attacker controls.** Corrupt the telemetry and you
corrupt both the diagnosis and the explanation of the diagnosis. There is no independent
reference to appeal to.

Our answer is to build a second predictor that **does not learn from that stream at all**.

- **Model A (Physics + Chemistry Informed)** is built from governing equations —
  electrochemical, thermal, and degradation-kinetic. Its parameters come from first
  principles plus a one-time calibration against trusted laboratory data, performed offline.
  No field telemetry ever updates it.
- **Model B (Data-Driven)** is the conventional ML/DL predictor — the strongest model we can
  build from data.
- The **disagreement between A and B is itself the security signal.** Under clean telemetry
  they converge. Under injected/corrupted data they diverge in a characteristic way. Under
  genuine degradation they diverge in a *different* characteristic way. That difference is
  what makes "real fault vs. fabricated fault" a learnable, explainable distinction rather
  than a guess.

This is the contribution. Physics-informed battery models exist; adversarial ML in BMS
exists; XAI for SOH exists. **Using a formula-grounded model as an independent trust anchor
to attribute faults to either physics or tampering — and then explaining that attribution —
is the gap we are filling.** The chemistry side is where the field is thinnest, so the
chemical-kinetics component of Model A is where we push hardest for novelty.

### Two scoping notes worth being precise about

These do not weaken the design — stating them precisely is what makes it defensible under
review.

**(a) Model A is immune at the *parameter* level, not at the *input* level.** Model A still
consumes live V/I/T at inference, so corrupted input yields a corrupted state estimate. What
the attacker *cannot* do is shift Model A's internal parameters, because those never come
from field data. The security value comes from a second property: Model A is **constrained**.
Its outputs must satisfy charge balance, energy balance, and thermal inertia limits
simultaneously. An attacker can push a number; making that number *physically self-consistent
across every constraint at once* is dramatically harder, and any inconsistency is a detection.
Model A is best described as a **consistency oracle**, not an incorruptible sensor. Model B,
by contrast, has a learned decision surface that adversarial inputs can be walked along —
Model A has no such surface to exploit.

**Design rule that follows:** Model B must never be retrained online on unattested field
telemetry. Online learning re-opens the parameter-poisoning channel we just closed. Retraining
happens offline, on attested data, with human sign-off.

**(b) "Unhackable" is not a claim we can defend; "detectable and attributable" is.** The
security goal is stated as: raise attack cost, and guarantee that any successful data
manipulation is *detected, localised, and explained* rather than silently believed. That is a
provable, evaluable property. We measure it, we do not assert it.

---

## 2. Component map

![System architecture](diagrams/00-overview.png)

**How to read it.** Stages 1–2 bring signed telemetry in and normalise it. The same live
stream then feeds **two independent predictors**: stage 3 (M1) on the left, built from
equations and calibrated only from the quarantined Tier T corpus, and stage 4 (M2) on the
right, learned from data. The adversary can corrupt the live stream, but has **no path** to
M1's offline calibration — that blocked arrow is the whole point of the design. Stage 5
fuses them, and stage 6 reads their disagreement to decide whether a fault is real or
fabricated. Stage 7a then repairs corrupted data while 7b diagnoses genuine faults; stage 8
serves the result.

### Detail sheets

The overview above carries numbers only, so it stays readable on paper. Each number is
expanded on its own one-page sheet in [`diagrams/`](diagrams/README.md):

| | Sheet | Covers |
|---|---|---|
| **1** | [L0 — Secure ingestion](diagrams/01-secure-ingestion.png) | signatures, replay window, mTLS, plane separation |
| **2** | [L1 — Preprocessing](diagrams/02-preprocessing.png) | normalisation, resampling, engineered features |
| **3** | [M1 — Physics + chemistry](diagrams/03-m1-physics-chemistry.png) | M1a/M1b/M1c, calibration, consistency vector |
| **4** | [M2 — Data-driven](diagrams/04-m2-data-driven.png) | model families, selection rule, no online learning |
| **5** | [M3 — Fusion](diagrams/05-m3-fusion.png) | the three fusion strategies compared |
| **6** | [M4 — Provenance XAI](diagrams/06-m4-provenance.png) | genuine vs. fabricated signatures, ambiguous class |
| **7a** | [M6 — Repair](diagrams/07a-m6-repair.png) | physics-constrained reconstruction |
| **7b** | [M5 — Diagnosis XAI](diagrams/07b-m5-diagnosis.png) | SHAP plus physics-parameter attribution |
| **8** | [L5 — Cloud platform](diagrams/08-cloud-platform.png) | audit log, role separation, consoles |
| **S** | [Attack simulator](diagrams/09-attack-simulator.png) | the offline harness that labels data for stage 6 |

The same set is also an editable Word document,
[`diagrams/architecture-sheets.docx`](diagrams/architecture-sheets.docx), and a printable
page, [`diagrams/print.html`](diagrams/print.html) — open it and print or save as PDF for
one sheet per page with a contents page.

The sheets are generated, not hand-drawn: edit
[`diagrams/make_diagrams.py`](diagrams/make_diagrams.py) and run `sh diagrams/build.sh` to
rebuild the images, the printable page and the Word document together.

## 3. Layer and model specifications

### L0 — Secure telemetry ingestion

The trust boundary. Everything downstream assumes L0's guarantees hold, so this is specified
first, not last.

| Control | Purpose |
|---|---|
| Per-message signature from an on-board secure element | Data origin authentication |
| Monotonic sequence counter + timestamp window | Replay attack rejection |
| Per-device rate limiting and schema validation | Flooding, malformed-payload rejection |
| Mutual TLS, certificate pinning | Transport security, MITM |
| Signed firmware + secure boot on the BMS node | Prevents the signing key being used by tampered firmware |

**Separation of planes (from the Indian auto-rickshaw incident):** that attack was not data
poisoning — it was **control-plane abuse**, an app issuing immobilise commands. Telemetry
(read) and command (write) paths are therefore separated at every level: different
credentials, different authorisation policy, and **no safety-critical actuation command
originates from the cloud or the consumer app.** The vehicle-side BMS retains local authority
to refuse any command that would violate a safety envelope. The cloud advises; it does not
immobilise.

### M1 — Physics + Chemistry Informed Model

Formula-based, no learning from field data. Three coupled sub-models:

**M1a — Electrochemical / equivalent-circuit**
- 2RC Thevenin ECM: terminal voltage from OCV(SOC), ohmic `R0`, and two RC branches
  (`R1C1`, `R2C2`) for charge-transfer and diffusion.
- OCV–SOC curve from low-rate pseudo-OCV characterisation.
- Optional escalation to a reduced-order SPM (single-particle model) if the ECM residual
  proves too coarse for early fault detection.

**M1b — Thermal**
- Lumped-capacitance energy balance: `mc·dT/dt = I²R_int + entropic term − hA(T − T_amb)`.
- Gives a hard bound on how fast temperature can physically change — the single most
  effective consistency check against injected thermal readings, since thermal mass makes
  step changes impossible.

**M1c — Chemical degradation kinetics** *(the novelty focus)*
- SEI growth: diffusion-limited, `√t` calendar term.
- Arrhenius temperature acceleration: `k = A·exp(−Ea/RT)`.
- Cycle-driven fade as a function of DOD, C-rate, and mean SOC.
- Lithium plating onset condition at low temperature / high charge rate.
- Capacity fade = calendar + cycling contributions; resistance growth tied to SEI thickness.

**Calibration protocol.** Parameters (`R0`, `Rct`, `Ea`, SEI rate constants, thermal
coefficients) are fitted **once, offline, on the trusted calibration corpus** (see
DATASETS.md, Trust Tier T), then frozen and version-pinned. Calibration data is never drawn
from a production vehicle. Re-calibration is a signed, reviewed release event.

**Outputs:** predicted `V̂`, `T̂`, `SOC`, `SOH`, capacity fade trajectory — plus the residuals
`r_A = observed − predicted` and a per-constraint **consistency vector** (charge balance,
energy balance, thermal rate, monotonicity of degradation). That consistency vector is M4's
most important input.

### M2 — Data-Driven Model

No architectural commitment up front — this is an empirical bake-off, and being open here is
deliberate:

- **Gradient-boosted trees:** XGBoost, LightGBM, Random Forest — strong tabular baselines on
  per-cycle features, and natively SHAP-friendly.
- **Sequence models:** LSTM, GRU, Temporal Convolutional Networks.
- **Attention:** Transformer.
- **State-space:** **Mamba / S4** — near-linear scaling in sequence length. Genuinely
  promising here, because battery telemetry is exactly the long-sequence regime where
  quadratic attention becomes the bottleneck. This is a credible novelty axis; to our
  knowledge selective state-space models are largely unexplored for BMS diagnostics.

Feature set: SOC, SOH, capacity fade, internal-resistance growth, temperature gradient,
voltage gradient, dQ/dV, Coulombic efficiency, energy throughput, C-rate.

Selection is by held-out cell-level performance, not by novelty. If LightGBM wins, LightGBM
ships — and that is a legitimate finding.

**Outputs:** predicted SOH/RUL/fault probability, residual `r_B`, and a calibrated
uncertainty estimate (quantile regression or deep ensemble — needed by M3).

### M3 — Fusion

Three candidate strategies, to be compared:

1. **Residual fusion (recommended starting point).** M1 predicts the physics-explainable part;
   M2 is trained to predict the *residual* M1 leaves behind. Interpretable, and degrades
   gracefully — if M2 is compromised or out-of-distribution, M1 still carries the prediction.
2. **Physics-informed loss (PINN-style).** M2 trained with a penalty term for violating M1's
   governing equations. Tighter coupling, and physically plausible outputs by construction.
3. **Uncertainty-weighted ensemble.** Weight A and B by their respective confidences; under
   suspected tampering, weight shifts toward A automatically.

Strategy 1 is also the most defensible under attack, because the physics term is never
learned from the attackable stream. Strategies 2 and 3 are evaluated as comparisons.

### M4 — XAI Layer 1: Provenance ("is this fault real or fabricated?")

The first of the two explainability layers, and the one that is architecturally novel.

**Input:** `r_A`, `r_B`, the M1 consistency vector, fused prediction, and a short temporal
window of each.

**Discriminating logic:**

| Signature | Genuine degradation | Data corruption |
|---|---|---|
| M1 consistency vector | satisfied — physics still holds | **violated** — charge/energy/thermal constraints break |
| `r_A` vs `r_B` | both drift together, slowly | diverge sharply and inconsistently |
| Temporal profile | monotonic, gradual, irreversible | abrupt, or implausibly reversible |
| Cross-sensor coherence | V, I, T stay mutually consistent | one channel moves without its physical partners |
| Rate of change | bounded by degradation kinetics | can exceed physical limits |

**Implementation:** a classifier over these features (genuine / injected / sensor-fault /
ambiguous), trained on labelled pairs from the attack simulator, with a VAE trained on
attested-clean data supplying a reconstruction-error term. Outputs a verdict, a confidence,
and — critically — an **attribution over which physical constraint was violated**, which is
what makes the verdict explainable rather than a black-box "suspicious" flag.

**Ambiguous is a first-class output.** Forcing a binary verdict on genuinely uncertain
evidence is how safety systems lose trust. Ambiguous escalates for review.

### M5 — XAI Layer 2: Diagnosis ("where, and why?")

Runs on data M4 has judged trustworthy (or on M6-repaired data, flagged as such).

- **SHAP / LIME** over M2's feature space → which measured features drove the prediction.
- **Physics-parameter attribution** over M1 → *which physical parameter drifted*: ohmic
  resistance, charge-transfer resistance, SEI thickness, usable capacity, thermal conductance.
  This is the part that yields a mechanism rather than a correlation — "charge-transfer
  resistance is up 40 % and capacity fade is tracking the SEI √t curve" is an actionable
  diagnosis; "feature 7 had high SHAP value" is not.
- **Localisation:** cell/module identification within the pack, where pack topology permits.
- **Output:** fault type, location, mechanism, severity, projected trajectory, and a
  maintenance recommendation.

Coupling the two attribution views — statistical (SHAP) and physical (parameter drift) — and
requiring them to agree is a strong internal consistency check. Disagreement is itself
diagnostic.

### M6 — Physics-Constrained Repair

When M4 says "corrupted", we do not simply discard the data — we reconstruct it.

- **Moving-horizon estimation / Extended or Unscented Kalman Filter** with M1 as the process
  model: the physics model propagates the state forward, and only measurements consistent
  with it are allowed to correct the estimate.
- Corrupted channels are treated as missing, and reconstructed from the physics model plus
  the surviving channels (current and voltage strongly constrain each other through the ECM).
- Repaired samples are **permanently flagged** downstream. Repaired data never enters a
  training set and never silently becomes ground truth.

This is the "de-corrupt the data" idea, done in the form that is defensible: physics-based
state reconstruction rather than statistical imputation, because statistical imputation
learned from possibly-poisoned data reintroduces the original problem.

### L5 — Cloud BMS platform

- **Append-only, tamper-evident audit log** (hash-chained) for every reading, verdict, and
  command. Non-repudiation matters as much as prevention.
- **Role separation:** fleet owner (diagnostics, history, maintenance) vs. driver
  (read-mostly health summary, alerts). Neither role gets a remote-disable capability.
- **Least privilege, scoped tokens, short expiry.** No shared or long-lived API keys.
- **Server-side authorisation on every request** — never trust a client-side role claim. The
  auto-rickshaw class of attack works precisely where the server trusts the app.
- Delivery as web console + mobile app over the same authenticated API.

### Attack Simulator (research harness, offline)

Not part of the production system — the instrument that generates labelled data for M4.

| Attack | Description |
|---|---|
| False Data Injection | constant bias, ramp, scaling on V/I/T |
| Sensor drift | slow bias accumulation, mimicking genuine degradation — the hardest case |
| Replay | re-transmission of an earlier healthy window |
| Spoofed anomaly | fabricating a fault where none exists |
| Masked fault | hiding a genuine fault by injecting healthy-looking data — safety-critical |
| Dropout / stuck-at | frozen or missing channels |
| Coordinated multi-channel | consistent injection across V, I, and T simultaneously — the strongest adversary, and the one that directly tests whether M1's constraint set is sufficient |

Attack strength is swept, and detection rate reported as a function of injection magnitude.
The evaluation must include an **adaptive adversary** with knowledge of M1's constraints —
that is the honest test, and reviewers will ask for it.

**Implemented** in `src/battery_loader/attacks.py`, driven by
`notebooks/attack_simulation_tier_f.ipynb`. The adaptive adversary is the `coordinated`
family: it scales V and I by the same gain, so the apparent ohmic resistance `V/I` is
unchanged and Joule heating still scales as `I²`, leaving an Ohm's-law check and a thermal
residual check with nothing to find. What it cannot preserve is coulomb counting — charge
throughput moves with the gain while the capacity trajectory and the OCV–SOC curve, both
reachable only through quarantined Tier T data, do not. How small a gain M4 can still catch
through that one surviving inconsistency is the headline number the simulator exists to
produce.

---

## 4. Evaluation plan

| Component | Metrics |
|---|---|
| M1 | Voltage/thermal RMSE vs. measured; capacity-fade trajectory error |
| M2 | SOH MAE/RMSE, RUL MAE, early-cycle prediction error (cell-level splits) |
| M3 | Improvement over best single model; **degradation under attack vs. M2 alone** |
| M4 | Precision/recall/F1 per class; detection rate vs. attack magnitude; false-positive rate on genuine degradation (the critical number) |
| M5 | Fault localisation accuracy; agreement between SHAP and physics attribution; expert plausibility review |
| M6 | Reconstruction error on synthetically corrupted windows with known ground truth |
| Platform | Threat-model coverage; audit-log integrity verification |

**The headline experiment:** M2 alone vs. M1+M2+M4 under identical attacks. If the hybrid
holds its diagnostic accuracy where the pure data-driven model is fooled, the thesis is
demonstrated. That single comparison is the paper.

**Non-negotiable controls:** cell-level (not cycle-level) splitting; genuine-degradation
negative controls in every attack experiment; and the physics model calibrated only on data
never used to evaluate the security claim.

---

## 5. Build order

| Phase | Deliverable | Gate |
|---|---|---|
| 1 | Unified data loader, unit normalisation, feature engineering | Features reproduce published values on a known dataset |
| 2 | **M1** physics + chemistry model, calibrated on Tier T | Voltage RMSE within literature range |
| 3 | **M2** data-driven bake-off | Beats published baseline on Stanford/HUST |
| 4 | **M3** fusion | Outperforms both parents on clean data |
| 5 | Attack simulator + labelled corruption corpus | Attacks are physically plausible |
| 6 | **M4** provenance XAI | Separates injected from genuine above chance, with low FPR |
| 7 | **M5** diagnostic XAI | Attribution agrees with known degradation physics |
| 8 | **M6** repair | Reconstruction beats naive interpolation |
| 9 | Cloud BMS platform | Threat model documented and covered |

M1 before M2 is deliberate: M1 is the trust anchor, its calibration data must be quarantined
before any attack work begins, and phases 6–8 all depend on it. Phases 1–4 are the minor
project; 5–7 the major project; 8–9 the extension.

---

## 6. Honest gaps

Stating these now is better than having them raised at review:

1. **No real attack data exists in our corpus.** Every attack is simulated. This is standard
   in the literature but must be declared as a limitation.
2. **All datasets are cell-level, not pack-level.** No CAN bus traffic, no BMS network
   telemetry, no multi-cell imbalance. Pack-level localisation in M5 is therefore partly
   architectural rather than empirically validated.
3. **No labelled real-fault dataset** (thermal runaway, internal short). Genuine faults are
   proxied by aging, second-life degradation, and end-of-life tests. Worth pursuing an
   internal-short or multimodal anomaly dataset to strengthen M4's "genuine" class.
4. **Chemistry model validation is indirect.** We cannot measure SEI thickness — we infer it
   from capacity fade and resistance growth. EIS data is the closest available anchor.
5. **The cloud platform will not be penetration-tested** at research scale. Security claims
   are threat-model-based and analytical, not the result of adversarial testing by a third
   party. Say so.

---

## 7. Open decisions

- ECM (2RC) vs. reduced-order SPM for M1a — start with ECM, escalate only if residuals demand.
- Whether M4 is a learned classifier or a rule-based constraint checker with learned
  thresholds. The rule-based variant is far more explainable and may be the better story.
- Whether Mamba is a headline contribution or a benchmark entry — depends on whether it
  actually wins in phase 3.
- Deployment split: how much of M1 runs on-vehicle (enabling local detection without cloud
  connectivity) vs. in the cloud. On-vehicle M1 is architecturally stronger — the detector
  sits inside the trust boundary — but is compute-constrained.
