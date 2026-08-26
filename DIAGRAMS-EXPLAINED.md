# The Diagrams, Explained in Plain Words

A companion to **`Ref Docs/Project Architecture Overview.pdf`**. That PDF is 22 pictures with
almost no prose. This document explains **every one of those 22 pictures, one at a time, in
ordinary language** — what it shows, how to read it, and the single point it is making.

You do not need to have read [ARCHITECTURE.md](ARCHITECTURE.md) or
[DATASETS.md](DATASETS.md) first. This document is the easy version; those two are the
precise version.

---

## The whole project in one paragraph, before any diagram

An electric car's battery constantly reports its voltage, current and temperature to a
computer. That computer decides "this battery is healthy" or "this battery has a fault".
The problem: **the same data stream that reports the fault can be faked by an attacker.**
If someone tampers with the numbers, the AI believes them, and the explanation it gives you
is a confident explanation of a lie.

Our fix is to build **two independent judges**:

- **M1** — a physics-and-chemistry model. It works from equations (how batteries actually
  behave), not from field data. An attacker cannot reach into it and change it.
- **M2** — a normal machine-learning model, the strongest one we can train from data.

When the data is clean, the two judges agree. When someone fakes the data, they disagree
**in a particular way**. When the battery is genuinely dying, they disagree **in a different
particular way**. Telling those two kinds of disagreement apart is the whole invention.

Everything in the 22 diagrams is either a part of that pipeline, the data that feeds it, or
the tests that keep the data honest.

---

## A mini-glossary (read once, refer back)

| Term | What it means in normal words |
|---|---|
| **Telemetry** | The stream of readings the car sends: voltage, current, temperature. |
| **V · I · T** | Voltage, Current, Temperature — the three raw measurements. |
| **SOC** | State of Charge. How full the battery is right now (like a fuel gauge, %). |
| **SOH** | State of Health. How much of its original capacity the battery still has (100 % = new). |
| **RUL** | Remaining Useful Life. How many cycles are left before it must be replaced. |
| **Cycle** | One charge + one discharge. |
| **Residual** | Prediction minus reality. "How wrong was the model?" Written `r_A` for M1, `r_B` for M2. |
| **OCV** | Open-Circuit Voltage. The battery's voltage when it's resting, doing nothing. It maps cleanly to SOC, so it's the reference curve. |
| **EIS / impedance** | A lab test that pokes the battery with tiny AC signals to measure its internal resistance in detail. |
| **SEI** | A crusty film that slowly grows inside a lithium battery. It's the main reason batteries age. |
| **Arrhenius** | The rule that chemical reactions speed up with heat, in a predictable way. |
| **SHAP** | A standard technique that says which input features drove a model's prediction. |
| **Tier T / F / V / C / X** | Our five buckets of data. Explained fully in section D0. |
| **Parquet** | An efficient file format for big tables. All our data was converted to it. |
| **Adapter** | A small piece of code that translates one lab's file format into our standard one. |

---

# PART 1 — The Architecture Sheets (pages 2–7 of the PDF)

Eleven pictures. One overview, then one detail sheet per stage.

---

## Image 1 — `00-overview.svg` · "System Architecture — Overview"

### What you're looking at
A flowchart of the entire system. Data enters at the top-left from the vehicle, and flows
through eight numbered boxes to the cloud at the end. Around the edges are coloured boxes
representing the **five data buckets** (T, F, V, C, X) that feed different parts.

### How to read it
Follow the arrows:

1. **Vehicle/pack** — sensors measure V, I, T. A tiny security chip inside the car signs
   each message, like a wax seal on a letter.
2. **Box 1 · L0 Secure ingestion** — the front door. Checks the seal is real.
3. **Box 2 · L1 Preprocessing** — cleans and standardises the readings.
4. Then the arrow **splits into two**, feeding both judges at once:
   - **Box 3 · M1** (physics) on one side
   - **Box 4 · M2** (data-driven) on the other
5. **Box 5 · M3 Fusion** — combines both answers.
6. **Box 6 · M4 Provenance** — asks the key question: *is this fault real, or fabricated?*
7. The path splits again based on that answer:
   - **Box 7a · M6 Repair** — if corrupted, rebuild the data.
   - **Box 7b · M5 Diagnosis** — if genuine, explain what's actually wrong.
8. **Box 8 · L5 Cloud platform** — shows the result to people and logs it permanently.

### The one thing to notice
There is an arrow marked **"NO PATH"** — a deliberately blocked arrow. It shows that the
attack simulator, and the attackable live data, have **no route** into M1's calibration.
That blocked arrow is the entire security argument drawn as a picture. If that arrow ever
existed, the project's claim would collapse.

Also note that the boxes only carry numbers, not paragraphs. That is on purpose — each
number gets its own full page next.

---

## Image 2 — `01-secure-ingestion.svg` · "L0 — Secure Telemetry Ingestion"

### What it shows
The front door of the system, and a table of every lock on that door.

### In plain words
Before we trust any reading, we check it really came from this car, and that it hasn't been
replayed or altered on the way. The table pairs each **control** with **what it defeats**:

| The lock | The attack it stops |
|---|---|
| Each message is signed by a chip inside the car | Someone forging messages from a fake source |
| Every message has a counter and a timestamp | Someone recording a healthy hour and replaying it later |
| Rate limits per device | Flooding us with junk |
| Schema and range checks | Impossible values ("temperature = 900 °C") |
| Mutual TLS + certificate pinning | Someone sitting in the middle intercepting traffic |
| Signed firmware / secure boot | A hacked car using its own real signing key |

### The separation-of-planes box
This is important and easy to miss. There are **two different channels**:

- **Read channel (telemetry)** — the car tells the cloud how it's doing.
- **Write channel (commands)** — someone tells the car to do something.

They use **different credentials and different permissions**, and critically: *no
safety-critical command ever originates from the cloud or a phone app.* The car keeps the
final say and can refuse anything unsafe. **The cloud advises; it never immobilises.**

This is a direct response to a real incident where an app was able to remotely disable
auto-rickshaws. That was not a data-poisoning attack — it was a *command* attack.

### The one thing to notice
This sheet is deliberately first, because everything later is stated as an "if". *If the
front door holds, then* the rest of the reasoning is valid. The sheet is also honest about a
limit: L0 stops tampering **in transit**. It cannot stop a sensor that was tampered with
inside the car. That's a different, narrower, but provable claim.

---

## Image 3 — `02-preprocessing.svg` · "L1 — Preprocessing"

### What it shows
The step that turns messy data from many sources into one clean, uniform table.

### In plain words
Different labs and different cars record data differently — one uses amps, another uses
milliamps; one samples every second, another every ten. Preprocessing fixes all that:
converts units, resamples onto a common clock, and chops the stream into cycles.

It also computes **engineered features** — derived numbers that are more useful than raw
readings. The sheet lists each one with *why we bother carrying it*:

| Feature | Why we keep it |
|---|---|
| SOC, SOH, capacity fade | These are the things we're trying to predict |
| Internal-resistance growth | Tracks the SEI film thickening inside |
| Temperature gradient | Feeds the "temperature can't change that fast" check |
| Voltage gradient | Used to check the sensors agree with each other |
| dQ/dV | A fingerprint of *how* the battery is degrading |
| Coulombic efficiency | Checks charge in vs. charge out balances |
| Energy throughput, C-rate | How hard the battery has been worked |

### The one thing to notice
The big highlighted rule: **stage 3 and stage 4 must receive the *exact same* table.**

Why this matters so much: the whole security signal is "M1 and M2 disagree". If they
disagree merely because they were fed slightly differently prepared data, then the alarm is
an artefact of our own plumbing, not evidence of an attack. So preprocessing is shared code,
versioned with the model, and **never** forked per model.

---

## Image 4 — `03-m1-physics-chemistry.svg` · "M1 — Physics + Chemistry Informed Model"

### What it shows
The trust anchor, broken into three sub-models, plus the list of consistency checks it
produces.

### In plain words
M1 doesn't learn. It calculates, using equations physicists and chemists already trust. It
has three parts:

**M1a — Electrochemical.** Models the battery as a simple electrical circuit (a resistor
plus two resistor-capacitor pairs). From how full the battery is, it predicts what the
voltage *should* be. If reality disagrees, that's a residual.

**M1b — Thermal.** An energy balance: heat in from resistance, heat out to the surroundings.
Its value is that it gives a **hard speed limit on temperature change**. A battery pack is
physically heavy; it cannot jump 10 °C in one second, ever. So a faked temperature reading
is exceptionally easy to catch. The sheet calls this "the sharpest single check".

**M1c — Chemical kinetics.** *(marked NOVELTY — this is where the research contribution is)*
Models the actual ageing chemistry: the SEI film growing roughly with the square root of
time, reactions accelerating with heat (Arrhenius), fade from cycling depending on how deep
and how fast you charge, and lithium plating when you fast-charge a cold battery.

### The consistency vector — the most important output
Below the three sub-models is a small table of four checks:

| Check | What it means in words |
|---|---|
| Charge balance | The charge you counted going in must match the current you integrated |
| Energy balance | Power in and out must match the energy stored |
| Thermal rate | Temperature cannot change faster than physics allows |
| Degradation monotonicity | A worn battery does not spontaneously heal |

The sheet says explicitly: **this vector, not the prediction, is what stage 6 depends on
most.** M1's job is less "predict accurately" and more "tell us whether the numbers are even
possible."

### The scope note — read this, it prevents an overclaim
M1 is protected at the **parameter** level, not the **input** level. It still reads live
V/I/T, so corrupt input in means corrupt estimate out. What an attacker *cannot* do is
change M1's internal constants — those come from offline lab data only.

The strength is that **all constraints must hold at once**. Pushing one number is easy;
making a fake number that is simultaneously consistent with charge, energy, heat and ageing
is very hard. The sheet's phrase: M1 is a **"consistency oracle, not an incorruptible
sensor."**

---

## Image 5 — `04-m2-data-driven.svg` · "M2 — Data-Driven Model"

### What it shows
The conventional AI half, presented as a competition between three families of model rather
than a decision already made.

### In plain words
Three candidate families are shown side by side:

- **Gradient-boosted trees** (XGBoost, LightGBM, Random Forest) — old-fashioned, extremely
  strong on table-shaped data, and easy to explain.
- **Sequence and attention models** (LSTM, GRU, TCN, Transformer) — the standard comparison
  set for time-series.
- **State-space models — Mamba / S4** *(marked NOVELTY AXIS)* — these scale nearly linearly
  with sequence length. Battery telemetry is exactly the case where Transformers get too
  slow, so this is a genuinely promising and largely unexplored angle.

### The selection rule box
How the winner is chosen:

- Split the data **by cell, never by cycle** (splitting by cycle leaks — cycles from the
  same cell are nearly identical, so the model would just be memorising).
- Judge on prediction error, then break ties on explainability and speed.
- **Novelty is explicitly not a criterion.** The sheet says: *"a boring winner is a
  finding."* If plain LightGBM beats Mamba, LightGBM ships and we report that honestly.

### The design rule at the bottom — non-negotiable
**M2 must never be retrained on live field data.** If it learned continuously from the
stream, an attacker could slowly teach it to accept their lies — which re-opens exactly the
hole the whole architecture exists to close. Retraining happens offline, on verified data,
with a human signing off.

### The one thing to notice
The closing line contrasts M2 with M1: M2 has a *learned decision surface*, and that surface
is precisely what an adversarial input creeps along. M1 has no such surface to exploit.

---

## Image 6 — `05-m3-fusion.svg` · "M3 — Fusion"

### What it shows
Three ways to combine the two judges, laid out as three cards to be compared.

### The three options in plain words

**1 · Residual fusion** *(recommended starting point)* — M1 predicts the part it can explain
with physics; M2 is trained only on **what M1 got wrong**. Think of physics as the first
draft and machine learning as the proofreader. If M2 is compromised or confused, the physics
answer still stands on its own.

**2 · Physics-informed loss (PINN)** — train M2 normally, but punish it whenever it produces
an answer that breaks the physics equations. Tighter coupling; outputs are physically
plausible by construction.

**3 · Uncertainty-weighted ensemble** — let each model say how confident it is, then weight
them accordingly. Attractive because under suspected tampering the weight automatically
shifts to physics. **But** the weighting itself becomes something an attacker can
manipulate — a new attack surface.

### Why option 1 wins
The banner underneath says it: in option 1 the physics term is **never learned from the
attackable stream**, so even an attacker with total control of the telemetry cannot move it.
Options 2 and 3 both let learned quantities influence the physics contribution, which
weakens the exact property stage 6 relies on.

### The one thing to notice
The last line is subtle and important: **fusion must not average away the disagreement.**
`r_A` and `r_B` are passed forward to stage 6 *individually*, untouched. The combined number
is for the human user; the pair of residuals is for the detector. If you blended them into
one number, you would throw away the security signal.

---

## Image 7 — `06-m4-provenance.svg` · "M4 — XAI Layer 1 · Provenance"

### What it shows
The most novel stage in the architecture, built around one comparison table.

### The question it answers
> Is this fault **real**, or **fabricated**?

### The signature table — the heart of the whole project
Five clues, and how each behaves in the two cases:

| Clue | Genuine degradation | Data corruption |
|---|---|---|
| M1's consistency checks | All satisfied — physics still holds | **Violated** — the constraints break |
| `r_A` vs `r_B` | Both drift together, slowly | Diverge sharply and inconsistently |
| Shape over time | Gradual, one-directional, irreversible | Abrupt — or implausibly reversible |
| Do the sensors agree with each other? | V, I and T stay mutually consistent | One channel moves alone, unpartnered |
| Speed of change | Bounded by how fast chemistry can work | Can exceed physical limits |

Read the two columns side by side: **real ageing obeys physics, faked data does not.** A
genuinely dying battery is still a battery. A tampered reading is a number typed into a
stream, and it leaves fingerprints.

### How it's built
A classifier over those clues, trained on labelled examples from the attack simulator, plus
a VAE (a model trained only on known-clean data that flags anything unfamiliar). It outputs
one of **four** classes: *genuine · injected · sensor-fault · ambiguous* — plus a confidence,
plus **which constraint was violated**. That last part is what makes the verdict explainable
rather than a black-box "suspicious" flag.

There's also an honest open question printed on the sheet: a **rule-based checker** with
learned thresholds might be more explainable than a learned classifier, and may be the better
story.

### The two boxes at the bottom
**"Ambiguous is a first-class output."** Forcing a yes/no answer on genuinely unclear
evidence is how safety systems lose people's trust. Ambiguous means: escalate to a human,
don't guess.

**The number that actually matters** is not the detection rate. It is the **false-positive
rate on genuine degradation** — how often we cry "attack!" at a battery that is simply old.
A detector that calls normal ageing an attack is worse than no detector at all.

---

## Image 8 — `07a-m6-repair.svg` · "M6 — Physics-Constrained Repair"

### What it shows
What happens on the "corrupted" branch out of stage 6.

### In plain words
When M4 says the data was tampered with, the obvious move is to throw it away. We don't. We
**rebuild** it.

The method: use M1 (the physics model) to predict what the state *should* be, then only allow
measurements that are consistent with physics to correct that prediction. Corrupted channels
are treated as **missing**, and reconstructed from physics plus the surviving channels —
current and voltage constrain each other tightly through the circuit model, so knowing one
tells you a lot about the other.

### Why not just use statistical filling-in?
This is the box on the right, and the reasoning is neat: an imputer *learned from data that
may itself be poisoned* would inherit the attacker's influence. The repair would quietly
carry the attack forward. Physics-based reconstruction has no such channel — its process
model was calibrated offline, on quarantined lab data, long before any attack existed.

The baseline it must beat in evaluation is naive interpolation (just drawing a straight line
across the gap).

### The one thing to notice
The red rule across the bottom: **repaired samples are flagged for life.** Repaired data
never enters a training set, never becomes ground truth, and is always shown as repaired
wherever a human sees it. This prevents reconstructed guesses from quietly becoming
"facts" six months later.

---

## Image 9 — `07b-m5-diagnosis.svg` · "M5 — XAI Layer 2 · Diagnosis"

### What it shows
The "genuine fault" branch — two ways of explaining a fault, side by side.

### The two views

**Statistical view (SHAP over M2).** Answers *"these inputs mattered most to the
prediction."* Necessary, but on its own it gives a correlation, not a cause. The sheet is
blunt about this: *"feature 7 had a high SHAP value"* is not something a mechanic can act on.

**Physical view (parameter attribution over M1).** Answers *which physical property
drifted*: ohmic resistance, charge-transfer resistance, SEI thickness, usable capacity,
thermal conductance. The example given: *"charge-transfer resistance is up 40 % and capacity
fade is tracking the SEI √t curve."* **That** is a mechanism, and it tells you what to do.

### The rule joining them
**The two views must agree.** Requiring the statistical and the physical explanation to point
at the same mechanism is a strong internal sanity check. And when they *don't* agree, that is
not noise to be smoothed over — the disagreement is itself diagnostic, and it escalates.

### Also produced
Location (which cell or module, where the pack layout allows it), severity, projected
trajectory to the replacement threshold, and a maintenance recommendation for the operator.

The sheet also states its own **known limitation** honestly: all our datasets are single-cell,
so pack-level localisation is currently architectural rather than proven on real data.

---

## Image 10 — `08-cloud-platform.svg` · "L5 — Cloud BMS Platform"

### What it shows
The delivery end: what people see, and how the record is kept honest.

### The controls table

| Control | Why |
|---|---|
| Append-only, hash-chained audit log | Every reading, verdict and command is recorded so it cannot be quietly rewritten later. Being able to *prove what happened* matters as much as prevention. |
| Role separation: fleet owner vs. driver | Different people see different things — and **neither** gets a remote-disable button. |
| Least privilege, short-lived scoped tokens | No shared, permanent API keys lying around. |
| Server-side authorisation on every request | Never believe the app when it says who it is — check on the server, every time. |

### The two consoles
**Fleet owner console** — diagnostics, fault history, maintenance scheduling, provenance
verdicts with repaired data clearly marked, audit-log export. And explicitly: *no remote
immobilise, at any privilege level.*

**Driver app** — a read-mostly health summary, alerts, and a plain-language explanation of
any active fault. No command authority over the pack whatsoever.

### The one thing to notice
The bottom banner names the attack class this design answers: the auto-rickshaw incident
worked because the **server trusted the client's claim about who it was**. Here, the server
never does. That's a one-sentence design principle with a real-world incident behind it.

---

## Image 11 — `09-attack-simulator.svg` · "S — Attack Simulator"

### What it shows
The research tool that generates the labelled examples M4 learns from. Note the label:
**not part of the production system.** It's a lab instrument.

### The attack menu

| Attack | What it does |
|---|---|
| False data injection | Add a constant offset, a ramp, or a multiplier to V/I/T |
| **Sensor drift** | Slowly accumulate a bias — deliberately designed to *look like* real ageing. **The hardest case.** |
| Replay | Re-send a recorded healthy window |
| Spoofed anomaly | Invent a fault that isn't there |
| **Masked fault** | Hide a *real* fault behind healthy-looking data. **Safety-critical** — this one can get someone hurt. |
| Dropout / stuck-at | Freeze a channel, or drop it entirely |
| **Coordinated multi-channel** | Fake V, I *and* T together, consistently. **The strongest adversary.** |

### How it's tested
Attack strength is **swept**, and detection rate reported as a curve against injection
magnitude — not as a single flattering headline number. Every attack run is paired with
genuine-degradation controls so the false-positive rate is measured at the same time.

### The adaptive adversary
This is the intellectually honest part. The real test isn't a naive attacker — it's one who
**knows M1's constraint list** and crafts injections designed to satisfy every one of them.
The coordinated multi-channel attack directly probes whether our constraint set is actually
sufficient. And the sheet commits in advance: *if a physically self-consistent forgery
exists, that is the finding, and it must be reported.*

### The headline experiment
Printed at the bottom, and it is the whole thesis in one line:

> **M2 alone versus M1 + M2 + M4, under identical attacks.** If the hybrid keeps its accuracy
> where the pure data-driven model is fooled, the argument is demonstrated. That single
> comparison is the paper.

---

# PART 2 — The Data Structure Sheets (pages 8–13 of the PDF)

Seven pictures about **the data**: what we collected, how it's divided, and what each piece
is allowed to be used for.

---

## Image 12 — `D0-corpus-overview.png` · "The Corpus — 14 datasets, 17 loader views, 5 tiers"

### What it shows
The top of the page has three boxes with arrows between them; below is a colour-coded list of
the five data buckets.

### The three boxes across the top — read them as a chain

- **Source datasets · 14** — the fourteen real battery datasets we downloaded (NASA,
  Stanford, CALCE, Oxford, HUST, Tongji, XJTU, ISU-ILCC, RWTH, Farasis, SDU, CALB, Na-ion,
  Zn-ion). ~44 GB, 11,452 files, all converted to Parquet.
- **Loader views · 17** — more than 14, because **four datasets get split into two pieces**.
  Why: one dataset can hold two different *roles*. CALCE's OCV folders are lab reference data,
  while its drive-cycle folders are attack targets — same lab, opposite jobs. So it's
  registered twice.
- **Tier slots · 18** — one more still, because XJTU is one entry in the registry but its
  Batch-5 cells get moved into a different tier when the loader runs.

### The five tiers — the core idea of the whole data design

| Tier | Name | Its job, in one line |
|---|---|---|
| **T** | Trusted calibration | Lab-bench data used to fit M1's constants. **Quarantined** — never attacked. |
| **F** | Field simulation | Stands in for live car telemetry. **The only data the attack simulator may touch.** |
| **V** | Validation | Held-out data for judging M2 and M3. Never seen during training. |
| **C** | Control | Real, genuine degradation that must **not** be flagged as an attack. |
| **X** | Transfer | Non-lithium chemistries (sodium, zinc). Reported separately. |

### The two boxes at the bottom

**"Why the partition is the experiment."** If a dataset both calibrates M1 *and* carries the
attacks used to test M4, the result is circular reasoning and a reviewer will spot it
immediately. So the rule lives **in code, not in convention** — a `TrustTier` value carried
by every dataset, and a function that raises an error if you try to attack Tier T data.

**"Where it is enforced."** Names the actual files: the tier enum in `schema.py`, the tier on
every dataset spec in `registry.py`, the `assert_attackable()` guard in `loader.py`, and two
tests that pin both directions of the rule.

### The one thing to notice
This diagram is really making one argument: *the quarantine isn't a promise we made, it's a
thing the code physically prevents.*

---

## Image 13 — `D1-tier-T-calibration.png` · "Tier T — Trusted Calibration"

### What it shows
Five blue cards, one per Tier-T dataset, each with its size, contents, and the specific job it
does. Plus a white card at the bottom about a special case.

### The five, in plain words

- **CALCE_OCV** (12 MB) — slow, careful open-circuit-voltage tests. This is where the
  fundamental "voltage ↔ how full it is" curve comes from. Noted caveat: **no temperature
  column**, so M1's thermal check can't run here.
- **Oxford** (251 MB, 8 cells) — pouch cells at a fixed 40 °C, characterised every 100 cycles.
  Gives both a very slow pseudo-OCV curve and clean thermal behaviour at a known ambient.
  Also the smooth reference that M6's repairs are measured against.
- **CALB** (78 MB, 30 cells) — small but described as *"the chemistry-kinetics workhorse"*.
  The reason: **five ambient temperatures from −10 °C to 45 °C.** That temperature spread is
  exactly what fitting the Arrhenius equation requires, and the −10 °C cells are where you can
  look for lithium plating. It also ships pre-computed dQ/dV and resistance values, so we can
  check our own calculations against the lab's.
- **NASA_AGING** (170 files) — impedance measurements across many cycles, giving resistance
  growth over a cell's life. Also serves as the clean baseline every attack run is paired
  against.
- **RWTH_EIS** (574 files) — impedance sweeps, split out of the larger RWTH dataset because
  they use a completely different set of columns.

### The white card at the bottom — the subtle point
**Tongji's impedance folder is Tier T, but sits inside a dataset that is otherwise Tier V.**
It's the only source giving raw impedance *and* the fitted circuit parameters together, which
makes it the single most valuable asset for M1.

The consequence stated on the card: the quarantine has to be enforced **at folder
granularity, not dataset granularity**. You cannot just label whole datasets and call it done.

---

## Image 14 — `D2-tier-F-field.png` · "Tier F — Field Simulation"

### What it shows
Three red cards — the only three data sources the attack simulator is allowed to corrupt.

### The three

- **CALCE_DYNAMIC** — three driving protocols at two charge levels. `FUDS` is urban
  stop-start driving (the main false-data-injection target), `US06` is highway high-power
  driving (the temperature-injection target), `DST` is a general dynamic baseline. Caveats
  printed right on the card: several of its columns are **all-zero placeholders**, and there's
  no temperature.
- **NASA_RANDOM** (84 files, ~8.6 M rows) — labelled **the hardest case**. The current follows
  a random walk across seven usage regimes. Random current means M4 must separate *malicious
  injection* from *legitimate wild variation* — much harder than spotting a spike in a
  smooth signal. A companion file labels every segment, so attacks can be aimed at specific
  operations.
- **XJTU Batch-5** — a second, independent random-walk source. Needed to prove the detector
  isn't just tuned to NASA's particular noise. **And it's the only Tier F source that carries
  temperature**, making it the sole place where M1's *complete* constraint set — thermal check
  included — can actually be exercised.

### The bottom box — why dynamic load is required, not preferred
Injecting a bias into a smooth constant-current lab cycle is trivially easy to spot, and a
detection rate measured that way would be **inflated**. So every Tier F source is either a
drive cycle or a random walk. It's a deliberate choice to make our own test harder.

Also noted: every attack run is paired with the same cells *un-attacked*, so there's always a
clean comparison.

---

## Image 15 — `D3-tier-V-validation.png` · "Tier V — Validation and Generalisation"

### What it shows
Six orange cards — roughly 31 GB, the bulk of the whole corpus. This is where M2 is trained
and judged.

### The six and their distinct roles

- **Stanford/MIT** (6.7 GB, 140 cells) — M2's primary training set. Comes with a ready-made
  per-cycle summary table, and has **both temperature and measured internal resistance**, so
  full fusion works here.
- **ISU-ILCC** (12 GB, 251 cells) — the scale case. Four parallel views per cell, with fade
  targets already computed. Practical note on the card: **filter on `Valid_cells.csv` first** —
  not every cell passed quality control.
- **Farasis** (9 GB, 123 cells) — the richest dataset. 1 Hz sampling, ~17.9 M rows per cell,
  and crucially SOC, temperature, resistance and energy are all **measured, not derived** —
  making it the reference for checking our own calculations. Warning on the card: split by
  **group**, not by cell, because cells in a group are near-identical siblings and would leak.
- **XJTU Batches 1–4 and 6** — protocol diversity: different charge rates and a simulated
  satellite profile. Batch-1 vs Batch-2 is a clean 2C-vs-3C comparison.
- **Tongji cycling** (130 cells) — a chemistry comparison (NCA vs NCM vs a blend) from the
  same lab with the same protocol, so chemistry is the only variable. No temperature channel.
- **HUST** (77 cells) — the fastest route to a first result, because remaining-useful-life
  labels are already computed. No temperature, so full fusion isn't available here.

### The bottom box — the hard constraint
Residual fusion needs M1 to actually run, and **M1's thermal sub-model needs a temperature
column.** So the datasets that support *full* fusion are: Stanford, SDU, Farasis (plus XJTU
and CALB where resistance can be derived). On HUST, Tongji and CALCE, fusion is limited to
the electrochemical and degradation parts. The instruction is to **say which is which when
reporting results**, rather than blurring it.

---

## Image 16 — `D4-tier-C-X-control-transfer.png` · "Tier C — Control · Tier X — Transfer"

### What it shows
Two tiers on one page: green cards for Control, purple for Transfer.

### Tier C — genuine degradation that must NOT be flagged

- **SDU** (86 cells) — the only dataset with a paired **first-life → second-life** trajectory
  for the *same physical cell*. This is the perfect trap: a second-life cell looks abnormal
  when measured against a first-life baseline, but nothing is attacking it. The card is
  blunt — *if M4 flags these, it is useless in the field.* Rule attached: keep both life
  phases of a cell on the same side of any split.
- **RWTH-Aachen** (48 cells) — follows each cell from beginning-of-life through cycling to
  end-of-life testing. End-of-life behaviour is genuinely extreme *and* genuinely real, which
  is exactly the confusion we need to survive. Quirk noted: **the filename is the metadata** —
  cell, phase, timestamp and procedure are encoded in `=`-separated filenames.

### Tier X — non-lithium chemistries

- **Na-ion** (133 MB) — sodium-ion, ~3.1 V nominal, in two different file layouts. Caveats:
  capacity stored as text strings, times as `hh:mm:ss` strings, no temperature.
- **Zn-ion** (1.0 GB, 160 cells) — zinc-ion, ~1.4 V nominal, small coin/pouch cells, not EV
  cells. Ships its own Coulombic-efficiency column, which is a **free independent check on our
  own formula**.

### The one thing to notice
The honest limitation printed on the Zn-ion card: **M1's chemistry sub-model does not
transfer.** SEI kinetics are specific to lithium; sodium and zinc cells age by different
mechanisms. So transfer experiments test M2 and M3 only — not the physics-chemistry model.
Saying this upfront prevents an overclaim.

---

## Image 17 — `D5-capability-matrix.png` · "What each view physically supports"

### What it shows
A **grid**. Rows are the 17 data views, columns are four capabilities: *temperature*,
*measured internal resistance*, *EIS/impedance*, *dynamic load*. A filled dot means the
dataset actually has that channel, populated with real numbers. Blank means it doesn't — or
it exists as an empty placeholder. The coloured letter beside each row is its tier.

### How to read it
Scan a row to find out what a dataset can do. Scan a column to find out who has a given
channel. Example: Stanford has dots for temperature and internal resistance, so M1 can run
fully on it. HUST has an empty row, so M1's thermal term simply cannot run there.

### Why the flags exist (top-right box)
M1's thermal sub-model cannot run without temperature. Asking for it on HUST is **a bug, not a
degraded result.** So the code checks the flag *before* building a model that needs the
channel — instead of discovering the problem as a column full of NaN halfway through a fit.

### What the matrix rules out (middle box)
It reads off three conclusions directly from the grid:

- **No temperature** → no thermal term, no full fusion: HUST, Tongji, CALCE, Na-ion, Zn-ion.
- **No measured resistance** → it has to be derived from current steps: NASA, Oxford, HUST,
  Tongji, XJTU, CALCE.
- **Impedance exists on only three** (Tongji, NASA #5, RWTH) — **and none of those three also
  has dynamic drive-cycle load.** So M1's impedance parameters are fitted on one population of
  cells and applied to a different one. The box ends: *"That is an assumption, not a result."*
  That's a limitation the matrix makes visually obvious, which is exactly the point of drawing
  it.

### Reading the matrix (bottom box)
Filled dot = present and populated. Blank = absent, **or present as a placeholder**. CALCE's
resistance and impedance columns exist in the files but are all zeros, so they show blank
here. A column of zeros is more dangerous than a missing column, because a model will happily
fit to it.

---

## Image 18 — `D6-component-assignment.png` · "Which dataset feeds which component"

### What it shows
A second grid, the companion to D5. Rows are datasets again, but the columns are now the
**six components** (M1 physics, M2 data, M3 fusion, M4 provenance, M5 diagnosis, M6 repair).

A **coloured tier letter in a box** = this dataset is a *primary* source for that component.
A **hollow circle** = *secondary*. The letter tells you the tier at the same time, so you can
see role and permission in one glance.

D5 asks *"what does this data physically contain?"* D6 asks *"what is it used for?"* Together
they justify every dataset's presence.

### The three explanation boxes

**"M1 needs ground truth, not volume."** A precise shopping list — for each physical
parameter, which dataset supplies it. The OCV curve from CALCE and Oxford; ohmic resistance
from Farasis, CALB and SDU; charge-transfer resistance from Tongji's *already-fitted*
impedance; thermal constants from Oxford, XJTU, Farasis, Stanford; the Arrhenius activation
energy from CALB's five temperatures. The point: M1 needs *the right* data, not lots of it —
CALB is 78 MB and indispensable.

**"M4 needs two opposing sets."** Tier F supplies attacks that must be caught; Tier C supplies
genuine degradation that must **not** be. And the sharpest line on the sheet: because the
sensor-drift attack is deliberately built to mimic real ageing, SDU and RWTH don't merely
measure the false-positive rate — **they define the decision boundary**. M1's consistency
vector is what breaks the tie, because drift breaks cross-sensor coherence while real ageing
does not.

**"Splitting rules."** Four rules, in one place: split by cell not cycle; Farasis by group;
SDU keeps both life phases together; and Tier T cells must never appear in any F or C
evaluation.

---

# PART 3 — Schema and Tests (pages 14–16 of the PDF)

Four pictures about the plumbing: how fourteen labs' incompatible files become one clean
table, and how we prove it stayed correct.

---

## Image 19 — `S0-schema-funnel.png` · "One schema out of seventeen"

### What it shows
A funnel. Down the left: nine grey boxes showing the **native column names** each lab
actually uses. An arrow points right into the machinery that converts them, and out the
other side comes one standard table.

### The problem, made visible
Look at how differently the same three measurements are named:

- Arbin cyclers (CALCE, SDU): `Test_Time(s)`, `Current(A)`, `Voltage(V)`
- BioLogic (Tongji): `time/s`, `Ecell/V`, `<I>/mA`
- NASA: `Voltage_measured`, and `Current_load` **or** `Current_charge` depending on the file
- Oxford: `t`, `v`, `q`, `T`
- RWTH: `Spannung`, `Strom`, `Temp1` (German) — **stored as text strings**
- CALB / Zn-ion / Na-ion: `电压(V)`, `电流(A)` (Chinese)

Fourteen labs, seventeen ways of writing the same thing.

### The machinery (right-hand side)
**Six adapters.** One generic adapter handles 11 of the views. Five special ones handle the
awkward cases (NASA's split files, RWTH's units row, RWTH's second schema, Na-ion's string
values, ISU's curve format).

**Three transforms every adapter applies, in order:**
1. **Rename** — map the source name onto our standard name.
2. **Coerce** — force everything to a number; anything unparseable becomes NaN rather than a
   silent text column.
3. **Scale** — multiply into standard units *after* renaming (mA → A, mAh → Ah).

**Out comes six standard columns:** `time_s`, `voltage_V`, `current_A`, `temperature_C`,
`capacity_Ah`, `cycle_index`.

**Plus travelling provenance** — attached to every table: which dataset it came from, which
cell, which files, its **trust tier**, and its capability flags. So the tier travels *with the
data*; you can never lose track of what a table is allowed to be used for.

### The rule at the bottom
A channel a lab never recorded comes back as **an all-NaN column, not a missing one**. So the
table has an identical shape for all seventeen views. Downstream code never has to ask "which
lab produced this?" — it just checks the capability flag when it needs a channel, and
otherwise reads six columns.

---

## Image 20 — `S1-adapter-fixes.png` · "What the conversion actually has to fix"

### What it shows
Seven cards, one per real problem found **in the actual files** — not assumed from the
papers. This is the "here's what actually went wrong" page.

### The seven problems

**1 · Unit drift — "the failure mode that does not raise".** Current arrives in amps from six
labs and milliamps from three. Nothing crashes; the numbers are just 1000× wrong. The card
makes a distinction worth understanding: for M2, a unit error is a *degraded* model. For M1 —
a physics model — it isn't degraded, **it is simply wrong**, and it silently invalidates every
residual downstream. *Fix:* a scale factor declared once per dataset, applied after renaming.

**2 · String-typed numerics.** RWTH stores voltage, current and temperature as text. Na-ion
stores capacity as text and time as `hh:mm:ss`. *Fix:* force-convert everywhere; parse the
time strings into seconds.

**3 · The units row.** Row 0 of every RWTH file is a header of unit labels ('V', 'A', 'Ah'),
not data. Left in, it silently corrupts any average. *Fix:* inspect row 0 and drop it if any
cell is non-numeric — and there's a test that asserts mean voltage lands between 2.0 and
4.5 V, which is exactly what a leaked units row would break.

**4 · Two schemas in one folder.** RWTH's 2,216 files are actually 1,642 cycling files plus
574 impedance files with completely different columns, all mixed together in one flat
directory. *Fix:* register them as two separate views.

**5 · Split files.** One NASA battery's data lives across three files, with the current column
named differently in each. *Fix:* a custom adapter that finds the sibling file and joins them.

**6 · Placeholder columns.** CALCE has resistance and impedance columns that are entirely
zeros. The card's key line: **a column of zeros is worse than a missing one** — M1 will
happily fit parameters to it and produce a confident, wrong answer. *Fix:* don't map them at
all, so they arrive as NaN and the capability flags say so.

**7 · Not fixed in code — fixed at extraction.** Filename problems, repaired once when the
corpus was built: `#` characters removed (a hosting platform rejects them), and Chinese
folder names that had arrived as garbled text were renamed to ASCII. **Only names changed —
the column headers inside the files were left untouched**, which is why the registry still
maps Chinese and German column names word for word.

### The one thing to notice
Every problem here shares a trait: **none of them crashes.** They all produce plausible-looking
numbers that are quietly wrong. That's precisely why the next two sheets exist.

---

## Image 21 — `S2-test-distribution.png` · "The test suite — 73 tests over 17 views"

### What it shows
Four green boxes at the top (test families that run against *every* dataset), then five
individual test cards below, then a total.

### The four families — each runs 17 times, once per view

| Test | What it checks, in words |
|---|---|
| `test_lists_cells` | The file patterns actually match real files on disk, and every cell reference carries valid paths |
| `test_loads_canonical_schema` | The first six columns are exactly our standard six, in the right order |
| `test_units_are_physically_plausible` | Voltage, current and temperature land inside a physically sensible window |
| `test_capabilities_match_reality` | If a dataset *delivers* temperature, it must also *declare* that it does — the flags can't drift out of sync with the files |

### The five single tests — rules that aren't per-dataset

- **`test_tier_t_is_protected_from_attack_simulation`** — trying to attack Tier T data must
  raise an error.
- **`test_tier_f_is_attackable`** — and attacking Tier F must **not** raise. *(These two
  together pin the quarantine from both sides — you can't loosen the rule without a test
  going red.)*
- **`test_xjtu_batch5_is_reclassified_as_field`** — the runtime tier reassignment actually
  happens.
- **`test_rwth_units_row_is_dropped`** — mean voltage lands in the plausible range.
- **`test_coulombic_efficiency_matches_lab_value`** — our calculation matches the lab's own
  published number to within 0.5 %.

**68 parametrised + 5 single = 73 tests.**

### What the suite is for (red box)
Explicitly *not* "does it run". A loader that silently returns millivolts, or leaves a units
row in, or mixes up two datasets, **does not raise** — it produces a model that is quietly
wrong. So the assertions are about **numbers being right**, not code executing. One honest
skip is noted: the impedance-only view has no voltage time series to check.

### Running it (blue box)
The command, plus a note that the data location is resolved automatically from three possible
places, and if none is found the suite **skips rather than fails** — so the same test file
runs unchanged on a laptop, in a notebook environment, or in CI.

---

## Image 22 — `S3-test-assertions.png` · "The numbers the tests assert"

### What it shows
The actual thresholds, in two tables. This is the most concrete page in the whole PDF.

### Voltage windows — the chemistry gate

| Chemistry | Accepted range | Why |
|---|---|---|
| Li-ion (15 views) | 2.0 – 4.5 V | The standard lithium range |
| Na-ion | 1.5 – 4.2 V | Sodium sits around 3.1 V nominal |
| Zn-ion | 0.5 – 2.2 V | Zinc sits around 1.4 V — **a generic range check would miss this entirely** |

That last row is the reason this table exists. One blanket "is the voltage sensible?" check
would either wrongly reject every zinc cell, or be so wide it catches nothing. Thresholds have
to know the chemistry.

### The other physical gates

| Gate | The rule | The mistake it catches |
|---|---|---|
| Peak current | under 500 A | Milliamps never converted — a 1000× error |
| Mean temperature | −40 to 90 °C | The wrong column picked up, or kelvin read as celsius |
| Row count | greater than 0 | A file pattern matching nothing — caught here, not later inside a model |
| RWTH mean voltage | 2.0–4.5 V over 100+ rows | Specifically pins the dropped units row |
| Coulombic efficiency | within 0.5 % of the lab's own value | Our arithmetic disagreeing with the lab's |

### The two boxes at the bottom

**"The quarantine, as two tests."** Spelled out: one test loads Tier T data and requires the
attack call to raise an error; the other loads Tier F and requires it *not* to. Together they
pin both directions, so **the quarantine cannot be quietly relaxed without a test going red.**

**"Validation against an outside number."** The Coulombic-efficiency test is special — it's
the only one that checks our arithmetic against a value *someone else* computed. The Zn-ion
lab published its own efficiency column alongside the raw capacities, so our definition of the
feature is confirmed by an independent source rather than by our own assumption of what it
should mean. Every other test checks internal consistency; this one checks us against the
outside world.

---

# The through-line: what all 22 pictures are collectively arguing

Read in order, the diagrams build one argument:

1. **Sheets 1–11** — build a detector whose reference point (M1) is unreachable by the
   attacker, then use the disagreement between it and the learned model as the alarm.
2. **Sheets D0–D6** — that only works if the calibration data is genuinely quarantined, so
   the data is partitioned into five tiers and the partition is enforced in code.
3. **Sheets S0–S3** — and that only works if the numbers are actually right, so seventeen
   incompatible formats are funnelled into one schema and pinned by 73 tests that check
   values, not just execution.

Take away any one layer and the layer above it stops meaning anything. That's why the PDF
puts all three in one document.

---

*Sources: sheet content from `diagrams/Architecture/`, `diagrams/Data Structure/` and
`diagrams/Tests/`; full specifications in [ARCHITECTURE.md](ARCHITECTURE.md) and
[DATASETS.md](DATASETS.md).*
