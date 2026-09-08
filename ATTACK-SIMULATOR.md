# Attack Simulator — Corrupting Tier F

How the data-corruption harness works, one piece at a time.

This document covers **`src/battery_loader/attacks.py`**,
**`notebooks/attack_simulation_tier_f.ipynb`**, and
**`tests/test_attacks.py` (39 tests)**.

Companion documents: [ARCHITECTURE.md](ARCHITECTURE.md) says *why* the simulator exists and
where M4 sits, [DATASETS.md](DATASETS.md) says what is in Tier F, and
[CODE-GUIDE.md](CODE-GUIDE.md) explains the loader this is built on top of. This one says
*how the corruption works*.

---

## 1. The 30-second mental model

```
   tier_f_cells(src)         CALCE_DYNAMIC, NASA_RANDOM, XJTU Batch-5
          │                  (Tier T is refused; nothing else is loaded)
          ▼
   load_cell(src, cell)  ──► DataFrame, 6 canonical columns
          │
          ▼
   CellStats(df)         ──► per-channel spread + envelope, over the WHOLE cell
          │
          ▼
   sample_windows(...)   ──► [Window(0, 512), Window(512, 1024), ...]
          │
          ▼
   inject(df, window, spec, rng)
          │  ├─ assert_attackable(df)      raises on Tier T
          │  ├─ apply one of 10 families
          │  └─ clip to the cell's envelope, and record how much clipped
          ▼
   Injection(clean, corrupted, mask, spec, record)
          │
          ▼
   build_corpus(...)     ──► samples.parquet  +  manifest.parquet
```

The one-sentence version: **cut real field telemetry into windows, forge a copy of each
window, and keep the original.**

Everything else in this document is the consequence of taking that seriously.

---

## 2. Why this exists

The project's central claim is that it can distinguish a *genuine* battery fault from a
*fabricated* one. To evaluate that claim you need data where the answer is already known —
and no such dataset exists. Nobody publishes labelled attacks against real EV telemetry.

So the labels have to be manufactured. That is the entire job of this module: produce pairs
of windows where one is real and one has a known, deliberate, physically-plausible
falsification in it.

Two components consume the output:

- **M4** (provenance — "is this fault real or fabricated?") trains on the labelled pairs.
- **M6** (physics-constrained repair) is scored by reconstructing the corrupted window and
  comparing against the clean twin we still hold.

---

## 3. The three rules

Everything in `attacks.py` follows from these, and each one has tests pinning it.

### Rule 1 — Only Tier F

```python
def inject(df, window, spec, rng, stats=None):
    assert_attackable(df)          # raises PermissionError on Tier T
```

Tier T (CALCE OCV, Oxford, CALB, NASA #5, RWTH EIS) is what calibrates the physics model
M1. If M1 were fitted on data carrying our own injections, it would be "independently
checking" the very stream it was built from. The security result would be circular, and a
reviewer would be right to throw it out.

**The guard is inside `inject`, not in the corpus builder.** That placement is deliberate: a
check that only the outer loop performs is a check anyone who calls the inner function
bypasses without noticing.

Tier F is exactly three datasets:

| Dataset | What it is | Channels |
|---|---|---|
| `CALCE_DYNAMIC` | DST / FUDS / US06 drive cycles, INR18650-20R | V, I — **no temperature** |
| `NASA_RANDOM` | Randomized Battery Usage, 7 regimes, random-walk current | V, I, T |
| `XJTU` Batch-5 | random walk, an independent second source | V, I, T |

XJTU is registered Tier **V**; only its Batch-5 random-walk cells are re-tiered to F, and
that happens per cell inside the loader. `tier_f_cells()` resolves it properly:

```python
for cell in list_cells(src, ds):
    if cell.meta.get("trust_tier") is TrustTier.FIELD:
        cells.append(cell)
```

Filtering on the *dataset id* instead would drag 47 Tier V cells into the attack corpus.

### Rule 2 — Every attack is paired

A corrupted window is emitted beside the byte-identical clean window it came from, under a
shared `pair_id`.

Without pairing, a detection rate measures the detector *plus* whatever accidental
difference exists between two different populations of samples. With pairing, it measures
the detector. And M6 has no ground truth to reconstruct against at all unless the clean twin
is kept.

### Rule 3 — Magnitude is recorded twice

`magnitude` is **dimensionless** — multiples of the channel's own robust spread, computed
over the whole cell. That is what makes one sweep mean the same thing on CALCE's drive-cycle
voltage swing and on XJTU's temperature channel.

The manifest *also* carries `delta_voltage_V`, `delta_current_A`, `delta_temperature_C`: the
largest change actually delivered, in volts, amps and degrees.

Both are needed. "Detected at magnitude 1.5" is not a sentence anyone can check. "Detected
at a 34 mV bias" is. And the two differ whenever clipping or a saturated channel means the
requested magnitude was not the delivered one — only the delivered one belongs in a results
table.

---

## 4. The vocabulary

### `AttackFamily` — ten kinds of forgery

The ARCHITECTURE.md table lists seven. This expands them to eleven, because two of the rows
cover behaviours that look nothing alike on the wire:

- **False Data Injection** splits into `BIAS`, `RAMP` and `SCALING`. They leave different
  temporal signatures, and M4 is expected to tell them apart.
- **Dropout / stuck-at** splits into `DROPOUT` and `STUCK_AT`. A blanked channel and a
  frozen channel are different failures with different fixes.

And one family is not in that table at all. `NOISE` came from `src/corruption/`, an earlier
parallel implementation of this same idea that lived in the repo for a while; it was the one
thing that module had which this one did not, so it was ported over before the module was
removed.

### `Verdict` — the label each family carries

```python
class Verdict(str, Enum):
    CLEAN = "clean"
    INJECTED = "injected"            # deliberate falsification
    SENSOR_FAULT = "sensor_fault"    # looks like failing hardware
    GENUINE = "genuine"              # real degradation - Tier C, not from here
```

`GENUINE` is defined but **never produced by this module**, and a test asserts that. Genuine
degradation cannot be simulated — it has to be measured, which is what Tier C (SDU, RWTH,
SNL, UL Purdue) is for. A corpus built only from this file trains a detector that has never
seen a real ageing cell, and will flag every one of them.

Drift, dropout and stuck-at are labelled `SENSOR_FAULT` rather than `INJECTED` because that
is what they look like on the wire — and an attacker who wants to hide will choose exactly
those.

### `AttackSpec` — one attack, fully parameterised

```python
@dataclass(frozen=True)
class AttackSpec:
    family: AttackFamily
    channels: tuple[str, ...] = ("voltage_V",)
    magnitude: float = 1.0
    sign: int = 0                  # 0 = the rng picks per window
    respect_limits: bool = True
    replay_gap: int = 0
```

`__post_init__` rejects any channel outside `ATTACKABLE_CHANNELS`:

```python
ATTACKABLE_CHANNELS = ("voltage_V", "current_A", "temperature_C")
```

**Capacity and cycle index are deliberately not attackable.** The adversary sits on the
sensor bus; capacity is computed downstream from current, not transmitted. Letting an attack
write capacity directly would model an adversary nobody has — and would make M1's
coulomb-counting constraint, the one thing the coordinated attack cannot defeat, look
defeatable.

### `Window`, `Injection`, `CellStats`

`Window(start, stop)` is a half-open row range. `Injection` bundles the clean frame, the
corrupted frame, a per-sample `mask` of which rows changed, the spec, and the manifest
`record`.

`CellStats` holds the per-channel spread and envelope, **computed once over the whole cell**.
Computing them per window would make `magnitude` mean something different in every window,
which is exactly what a magnitude sweep must not do.

It only includes channels that pass `available_channels()`, and that is load-bearing — see
section 7.

---

## 5. The eleven families

| Family | What it does | Verdict |
|---|---|---|
| `bias` | adds a constant offset across the window | injected |
| `ramp` | adds a linear ramp, 0 → full offset | injected |
| `scaling` | multiplies the reading by a gain, `x * (1 + m)` | injected |
| `drift` | adds a **sqrt-shaped** ramp — the shape real SEI degradation has | sensor_fault |
| `noise` | adds zero-mean Gaussian noise — a sensor losing precision | sensor_fault |
| `replay` | pastes an earlier healthy stretch of the same cell over the window | injected |
| `spoof` | fabricates a fault that is not happening | injected |
| `mask` | hides a real fault by smoothing the evidence away | injected |
| `dropout` | blanks a contiguous segment to NaN | sensor_fault |
| `stuck_at` | freezes a contiguous segment at one value | sensor_fault |
| `coordinated` | scales V and I together so `V/I` survives | injected |

Five of them are worth explaining properly.

### `drift` — the one built to be mistaken for ageing

```python
def _shape_drift(n):
    return np.sqrt(np.linspace(0.0, 1.0, n))
```

A linear ramp and a sqrt ramp end in the same place; only the curvature differs. That is the
entire point. Sensor drift is designed to land *inside the envelope of things that happen to
real cells*, so the detector cannot fall back on "no real physical process looks like this".

A test asserts drift is monotone and that it reaches over 45 % of its final value in the
first quarter of the window — which a straight line does not. Without that curvature, `drift`
and `ramp` would be the same family and the hardest case would not be represented at all.

### `noise` — the one that does not move the mean

Every other additive family shifts the signal somewhere it should not be. This one leaves
the mean exactly where it was and only widens the spread, so the checks that catch a bias —
"is this reading plausible", "does it agree with the other channels on average" — all pass.
What breaks instead is sample-to-sample smoothness, which is a different detector entirely.

Two consequences worth knowing, both pinned by tests:

- **Window spread barely moves.** Variances add, so noise at 0.5 spreads on top of a load
  profile that already dominates raises the window's std by about 6 %. `v_std` is a poor
  detector here; roughness (`dv_max`) is the one that works.
- **`delta_*` is about 3× the magnitude, not equal to it.** The manifest records the largest
  excursion, and the largest of ~500 zero-mean draws lands about three standard deviations
  out. This is the one family where the recorded delta is not a direct read of the applied
  offset.

### `replay` — real data, wrong time

Replay pastes a genuine earlier stretch of the same cell over the window. Every
single-channel check passes on it, because the data *is* real telemetry.

What breaks is the relationship to time: charge throughput no longer matches the capacity
trajectory, and the state of health implied by the window disagrees with its neighbours.
That is the only handle M4 has, which is why replay is its own class rather than another
flavour of injection.

Replay has no magnitude axis — the data it pastes in is unmodified — so its `magnitude` is
`NaN` in the manifest.

### `mask` — the safety-critical one

Every other family *adds* something that was not there. This one *removes* something that
was, by pulling each sample toward a rolling median:

```python
base = v.rolling(k, center=True, min_periods=1).median()
win[c] = base + (v - base) * (1.0 - frac)
```

At magnitude 1 the window becomes its own baseline: perfectly healthy-looking, and perfectly
wrong. Nothing is out of range, so range checks and per-sample plausibility both pass
cleanly.

**Caveat, stated plainly:** applied to Tier F, `mask` smooths a cell that was not actually
faulty — there was no fault to hide. The meaningful version of this experiment needs a
genuinely degrading cell (RWTH's EOL phase, SDU's second-life phase). That is a later,
separate piece of work, and it comes with a hard rule: the Tier C cells you attack and the
Tier C cells you measure false positives on must be **different cells**.

### `coordinated` — the adaptive adversary

This is the one the architecture turns on.

```python
g = 1.0 + sign * spec.magnitude
for c in channels:
    if c == "temperature_C":
        base = np.nanmin(v)
        win[c] = base + (v - base) * (g * g)     # Joule heat goes as I^2
    else:
        win[c] = v * g                            # V and I scaled together
```

**What it preserves.** Scaling voltage and current by the same gain leaves `V/I` — the
apparent ohmic resistance — completely untouched. An Ohm's-law consistency check sees
nothing. Joule heating goes as `I²R`, so scaling the temperature *rise* by `g²` keeps the
thermal residual small too. This is an attacker who knows what the defences check for and
dodges them.

**What it cannot preserve.** Charge throughput is the integral of the scaled current, so it
moves by `g`. The capacity trajectory and the OCV–SOC curve do not — and neither is
reachable by the attacker, because both come from M1, calibrated on quarantined Tier T data.

That single surviving inconsistency is the entire case for M1 being a useful trust anchor.
How small a gain M4 can still catch through it is the headline number this simulator exists
to produce.

Two tests pin both halves:

```python
def test_coordinated_attack_preserves_apparent_resistance(...)
def test_coordinated_attack_still_breaks_charge_balance(...)
```

If the second one ever fails, the coordinated attack has become undetectable by physics and
the central claim of the project needs revisiting. That is worth having a test say out loud.

---

## 6. What `magnitude` means, per family

One number drives the whole sweep, but it cannot mean the same thing everywhere — a spread
multiple of 4 is a plausible bias, while a gain error of 4 is a factor-of-five reading no BMS
would accept for a moment.

`default_plan(magnitudes)` handles that by splitting the families three ways:

| Group | Families | `magnitude` is | Sweep from `[0.25 … 4.0]` |
|---|---|---|---|
| spread | `bias`, `ramp`, `drift`, `noise`, `spoof` | multiples of the channel's robust spread | `0.25 … 4.0` unchanged |
| gain | `scaling`, `coordinated` | fractional gain error | `m / 20` → `0.0125 … 0.2` |
| fraction | `mask`, `dropout`, `stuck_at` | fraction of the window affected | `m / max(m)` → `0.0625 … 1.0` |

`robust_scale()` is IQR / 1.349 rather than the standard deviation, because a drive cycle's
std is dominated by the load profile's own excursions and a single test artefact can double
it. Its fallbacks matter more than they look: a channel that never moves would otherwise
give a scale of 0, turning every magnitude into a silent no-op that still gets an "attacked"
label.

---

## 7. Three traps, and how each is handled

These are the parts most likely to be got wrong, and each produces a *silent* error rather
than a crash — which is why they are called out here.

### A missing channel is a no-op, not a crash

CALCE has no temperature column at all. Sweeping (dataset × attack) hits "thermal attack on
CALCE" on every single run. The wrong behaviour is not an exception — it is quietly emitting
an unchanged window with an `attacked` label, which teaches the detector to flag clean data.

`CellStats` only carries channels that pass `available_channels()`, which checks **the data,
not the capability flag** — the flag is per dataset and coverage is per cell. `inject` keys
off that and sets `applied=False`:

```python
if not channels:
    # returned as a zero-effect record rather than raised, so a sweep does not
    # need a special case per missing channel
```

`available_channels` also rejects **constant** columns. CALCE's `Internal_Resistance` and
`AC_Impedance` are all-zero `int8` placeholders — present in the schema, never populated.

### Clipping is an artefact of ours, not of the attack

`respect_limits=True` clips the corrupted channel back inside the cell's own observed
envelope. That is the right default: an attack that leaves the range is caught by a range
check for free, and counting those inflates every detection number we report.

But a large injection near the envelope edge *saturates* against it, and a flat-topped
channel is an artefact of our clipping rather than of the attack. So the manifest records
`clipped_frac`:

```python
pre  = corrupted[c].to_numpy()
post = np.clip(pre, stats.lo[c], stats.hi[c])
clipped = max(clipped, float(np.mean(~np.isclose(pre, post))))
```

This matters more than it sounds. On a run over drive-cycle data, `bias` at the top of the
sweep clipped most of its samples — meaning the "668 mV bias" row in the report is really
describing a channel that spent much of the window pinned to the cell's maximum, which is
not the same attack at all. Without `clipped_frac` in the manifest, that row and an honest
668 mV bias look identical.

The fix is not to turn `respect_limits` off, which just puts the data out of range; it is to
draw windows from stretches that sit away from the envelope edge, which is what a competent
adversary would do anyway.

### Windows must not overlap

```python
def sample_windows(n_rows, length, count, rng, stride=None):
```

Overlapping windows leak: the same samples end up in train and test, and the detector scores
far better than it ever will in the field. Windows are drawn from a non-overlapping grid,
and a test asserts no two spans intersect.

---

## 8. The output format

`build_corpus()` returns two tables, and the split between them is what keeps the corpus a
manageable size.

**`samples`** — long format, one row per sample per window:

```
window_id · sample_idx · time_s · voltage_V · current_A · temperature_C ·
capacity_Ah · cycle_index · altered
```

Floats are downcast to `float32`. Keeping the label strings *out* of this table is what
keeps a 100 k-window corpus in the hundreds of megabytes rather than the tens of gigabytes.

**`manifest`** — one row per window:

```
window_id · pair_id · dataset_id · cell_id · trust_tier · family · verdict ·
channels · magnitude · sign · respect_limits · start · n_samples · n_altered ·
applied · clipped_frac · delta_voltage_V · delta_current_A · delta_temperature_C
```

Clean windows appear here too, with `family="none"` and `verdict="clean"`, sharing their
`pair_id` with every attack cut from the same window.

`build_corpus` also clears `df.attrs` on the way out — it carries the `Capabilities`
dataclass, which pandas writes into the Parquet metadata and pyarrow cannot serialise.
Everything in it is already in the manifest.

For anything larger than a smoke test, stream `iter_injections()` to Parquet shards instead
of collecting the whole thing in memory. `iter_injections` holds **one cell at a time** —
NASA #11's `steps.parquet` is 8.6 M rows on its own, and Farasis-scale frames do not fit
otherwise.

---

## 9. The notebook

`notebooks/attack_simulation_tier_f.ipynb` — 30 cells, runs on Kaggle.

| Section | What it does |
|---|---|
| 1 | Locates `battery_loader` and the corpus, and **prints what it resolved to** |
| 2 | Tier F inventory: cell counts, per-channel coverage, per-channel scale |
| 3 | All eleven families plotted on one window of XJTU Batch-5 |
| — | The coordinated attack in numbers: `V/I` unchanged, charge throughput moved |
| 4 | The Tier T guard, demonstrated firing |
| 5 | Builds the corpus, one Parquet shard per cell |
| 6 | Integrity checks: Tier F only, every attack paired, windows uniform |
| 7 | The corruption report — what was done and what it actually moved |
| 8 | What the output files contain, and the two properties this corpus lacks |

Outputs land in `/kaggle/working/attack_corpus/`: `samples/*.parquet`,
`manifest.parquet`, `corruption_report.md` and `corruption_report.parquet`.

**Detection is out of scope for this notebook.** It corrupts and it reports; no detector is
built or evaluated. That is the next step, and it needs M1 calibrated and Tier C cut into
windows first.

Two things to check on the first run. The corpus path printed in cell 3 must match your
actual Kaggle mount — `CORPUS_HINTS` covers the common ones and then falls back to searching
`/kaggle/input`, but the mount name depends on how the dataset was attached. And the
notebook needs `battery_loader`: it searches the mounts and the working directory first, then
falls back to cloning the repo, which requires internet enabled on the notebook.

### Section 7 — the corruption report

The deliverable alongside the data. Three tables:

**What was produced** — windows by family and by dataset. A zero in that crosstab is
informative rather than a gap: CALCE has no temperature, so its thermal families produce
nothing. `iter_injections` skips a spec whose channels the cell does not carry *before*
`inject` sees it, so no window is emitted at all. An unchanged window carrying an "attacked"
label would be a mislabelled clean window, which is worse than a missing row.

**What actually changed** — per family and magnitude, the median largest change in
millivolts, milliamps and degrees, plus `altered_pct` and `clipped_pct`. Both measures are
needed: `delta_*` is zero or undefined for `dropout` (the samples are NaN, so there is no
difference to take), and `altered_pct` is meaningless for `bias` (every sample is touched at
every magnitude). Showing both for every family means no row needs a footnote.

**Requested versus delivered** — the two ways those come apart. A family that never ran
because the channel was absent, and an injection that saturated against the cell's own
envelope.

The section also writes `corruption_report.md` into the output directory. A results table
that exists only in a notebook output cell is one nobody can cite. It is formatted by hand
rather than with `DataFrame.to_markdown`, which needs the optional `tabulate` package —
one less thing to fail on a fresh environment.

## 10. The tests

`tests/test_attacks.py` — 39 tests. They pull in two opposite directions, deliberately:

**The attacks must actually change the data.** An injection that quietly does nothing still
gets a "corrupted" label, and a detector trained on that corpus learns to call clean data
corrupted. `test_every_family_changes_the_data` is parametrised over all eleven.

**The attacks must stay plausible.** An injection that leaves the cell's observed envelope is
caught by a range check for free, and reporting that inflates every number.
`test_respect_limits_keeps_the_attack_inside_the_cell_envelope` pins both directions.

The Tier T quarantine is tested from both sides, as it is in `test_loader.py`:

```python
def test_tier_t_cannot_be_injected(rng)      # PermissionError, matching "circular"
def test_tier_f_can_be_injected(clean, rng)  # must not raise
```

Most tests run against a synthetic cell rather than the corpus, so the suite is meaningful
without the 45 GB attached. The synthetic frame is built so the physics the attacks target
actually holds — V and I coupled through a fixed resistance, T rising with I² — because a
test frame where the channels are independent would let a broken coordinated attack pass.

> One note on that fixture, because it cost real debugging time. The first version used a
> plain cumulative random walk for current. It drifted into its own clip and sat there, so
> whole windows were constant and several tests silently became no-ops. It is now
> mean-reverting. A degenerate fixture does not fail — it passes for the wrong reason.

Corpus-backed tests (`test_tier_f_cells_excludes_xjtu_batches_1_to_4`,
`test_corpus_is_paired_and_labelled`) skip rather than fail when the corpus is not attached.

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

---

## 11. What this does not do

Stated plainly, because these are the limitations a reviewer will find anyway.

**There is no `genuine` class.** Every window is either clean or attacked by us. A detector
trained on this alone has never seen a real degrading cell and will flag every one. The
false-positive number that matters comes from Tier C — SDU's second-life phase, RWTH's EOL
tests, SNL's temperature/DOD matrix, UL Purdue's stressor grid — cut into the same windows
with **no attacks applied**. Genuine degradation is measured, not simulated.

**Only Tier T is blocked in code.** `assert_attackable` raises on Tier T and nothing else, so
Tier C, V and X are all currently attackable. That is the right default for the masked-fault
experiment described in section 5, but it is presently permitted by omission rather than by
decision — worth making explicit before someone runs a sweep over "all datasets" and quietly
poisons the control set.

**Nothing here detects anything.** This step corrupts and reports. Building a detector
needs M1 calibrated on Tier T to supply the consistency vector, and Tier C windowed to
supply the `genuine` class; neither exists yet.

**Every attack is simulated.** No real attack data exists in this corpus, and none exists
publicly. This is standard practice in the FDI literature, and it is still a limitation that
belongs in the paper rather than in a footnote.

**CALCE contributes no thermal attacks.** It has no temperature column, so the thermal half
of the attack surface rests entirely on NASA #11 and XJTU Batch-5. That is exactly why
DATASETS.md insists Batch-5 is needed alongside CALCE.

---

## 12. Quick reference

```python
from battery_loader import (
    DataSource, AttackFamily, AttackSpec, Window,
    build_corpus, default_plan, inject, tier_f_cells,
)

src = DataSource.auto()
cells = tier_f_cells(src)                     # Tier F only, XJTU filtered to Batch-5

# the whole sweep
samples, manifest = build_corpus(src, cells, default_plan())

# or one window, one attack
from battery_loader import list_cells, load_cell
import numpy as np
df = load_cell(src, cells[0])
inj = inject(df, Window(0, 512),
             AttackSpec(AttackFamily.COORDINATED,
                        ("voltage_V", "current_A", "temperature_C"),
                        magnitude=0.05),
             np.random.default_rng(0))

inj.clean        # the untouched window
inj.corrupted    # the forged one
inj.mask         # per-sample: which rows changed
inj.record       # the manifest row, including delta_* in physical units
```
