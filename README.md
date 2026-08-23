# EV-Battery-Framework

A Secure and Explainable AI Framework for Intelligent Battery Diagnostics and Predictive
Analytics in Electric Vehicles

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — system design: the physics/chemistry model, the
  data-driven model, their fusion, and the two explainability layers.
- **[DATASETS.md](DATASETS.md)** — the 14-dataset corpus, what each one is for, and which
  component it feeds.

## Loader quickstart

```python
from battery_loader import DataSource, list_cells, load_cell

src = DataSource.auto()            # Kaggle input, local Datasets/, or Datasets.zip
cells = list_cells(src, "HUST")
df = load_cell(src, cells[0])      # canonical columns, SI units
```

Every dataset returns the same columns regardless of which lab it came from:

```
time_s · voltage_V · current_A · temperature_C · capacity_Ah · cycle_index
```

Channels a lab did not record are all-NaN rather than missing, so the frame shape is stable.
`df.attrs` carries `dataset_id`, `cell_id`, `trust_tier`, and `capabilities`.

### Trust tiers

Datasets are partitioned by what they are allowed to do. The physics model is only a valid
independent reference if the data calibrating it never carries injected attacks, so that rule
is enforced in code rather than by convention:

```python
from battery_loader import assert_attackable

assert_attackable(df)   # raises PermissionError on Tier T (calibration) data
```

| Tier | Meaning | Datasets |
|---|---|---|
| **T** | calibrates the physics model — quarantined | CALCE_OCV, Oxford, CALB, NASA_AGING, RWTH_EIS |
| **F** | attack simulation substrate | CALCE_DYNAMIC, NASA_RANDOM, XJTU Batch-5 |
| **V** | held-out validation | Stanford, HUST, Tongji, XJTU, ISU_ILCC, Farasis |
| **C** | genuine degradation, must not be flagged | SDU, RWTH |
| **X** | chemistry transfer | NAion, ZNion |

### Running on Kaggle

`DataSource.auto()` finds the corpus without configuration — it checks `/kaggle/input/*/Datasets`
first, then a local `Datasets/` folder, then `Datasets.zip`. The same notebook runs in all three
places unchanged.

### Tests

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

The suite checks physical plausibility per chemistry (a Zn-ion cell must read ~1.4 V, not 3.7 V),
that capability flags match what the files actually contain, that the trust-tier quarantine
holds, and that derived features match values the labs computed themselves.

---

## Progress log

### Week 5 · 17–23 August 2026
*(includes the session running past midnight into 24 August)*

**Architecture redesigned (revision 2).** Replaced the dataset-first plan from the original
proposal with a component architecture built around one idea: a physics + chemistry model
whose parameters are calibrated offline and never from field telemetry, running alongside a
conventional data-driven model. Because an attacker who corrupts the live stream cannot move
the physics model, the disagreement between the two becomes the signal for telling a real
fault from a fabricated one. Written up in [ARCHITECTURE.md](ARCHITECTURE.md) with the full
component stack — secure ingestion (L0), physics/chemistry (M1), data-driven (M2), fusion
(M3), provenance XAI (M4), diagnostic XAI (M5), physics-constrained repair (M6), and the
cloud BMS platform (L5) — plus an evaluation plan, a nine-phase build order, and a stated
list of gaps.

**Architecture diagram.** Hand-authored SVG replacing the original Mermaid block, which was
too dense to read. The diagram makes the security argument visual: the adversary reaches the
live telemetry stream but has a blocked path to the offline calibration corpus.
([architecture.svg](architecture.svg) · [architecture.png](architecture.png))

**Dataset corpus documented.** All 14 datasets (~41 GB, 11,452 files) catalogued in
[DATASETS.md](DATASETS.md) — verified on-disk structure, column schemas and file counts read
directly off the files rather than from the source papers. Datasets are now partitioned by
**trust tier**, so the data that calibrates the physics model is quarantined from the attack
evaluation; without that split the security result would be circular. Also recorded why the
corpus was converted to Parquet, and five corpus-level gaps including the absence of any
real attack data or labelled real-fault dataset.

**Corpus prepared for hosting.** Found and fixed two problems blocking the Kaggle upload:
142 filenames containing `#` (rejected outright), and 741 files and folders whose Chinese
names were stored without the UTF-8 flag, which would have arrived as mojibake *after* a
successful upload. Both fixed by normalising names to ASCII during a single extract pass,
verified collision-free, then repacked. Final archive checks: 11,452 files, zero size
mismatches against the source, and a full CRC test passing on all 41 GB.

**Unified data loader — build phase 1 complete.** All 17 dataset views load into one
canonical schema in SI units, so downstream code never needs to know which lab a cell came
from. Trust tier is a first-class field and `assert_attackable()` refuses to let the attack
simulator touch calibration data. `DataSource.auto()` resolves the corpus from a Kaggle
mount, a local folder, or the zip, so the same notebook runs unchanged in all three. 72 tests
pass against real files, covering physical plausibility per chemistry, capability flags,
tier enforcement, and a validation gate checking derived Coulombic efficiency against the
lab's own published values.

**Corrections found by testing.** Two claims in `DATASETS.md` were wrong and are fixed:
RWTH uses ordinary dot decimals rather than German comma decimals, and the real parsing
hazard is a units header row at index 0. Its 2,216 files also hold two different schemas —
1,642 cycling and 574 EIS — now registered separately.

**Repository hygiene.** Feature branches merged and removed, leaving only `mainstream`.
Added a `.gitignore` for the corpus and reference papers after a stray `git add -A` began
writing the 41 GB archive into `.git`; the 9.1 GB it had written was reclaimed.

*Deliverables: 2,175 lines across 13 files — `ARCHITECTURE.md`, `DATASETS.md`, the
architecture diagram, and the `battery_loader` package with its test suite.*

**Next:** feature engineering (`features.py`) — SOC, SOH, capacity fade, internal-resistance
growth, dQ/dV, Coulombic efficiency — validated the same way, against values the labs
computed themselves.
