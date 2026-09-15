# EV-Battery-Framework

A Secure and Explainable AI Framework for Intelligent Battery Diagnostics and Predictive
Analytics in Electric Vehicles.

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — system design: the physics/chemistry model, the
  data-driven model, their fusion, and the two explainability layers.
- **[DATASETS.md](DATASETS.md)** — the 14-dataset corpus, what each one is for, and which
  component it feeds.
- **[ATTACK-SIMULATOR.md](ATTACK-SIMULATOR.md)** — the data-corruption harness: the ten
  attack families, the Tier F quarantine, and how the labelled corpus is built.
- **[WEEK-8.md](WEEK-8.md)** — Week 8 implementation: feature engineering, Tier C harvesting,
  M1 physics calibration, and M2 baseline bake-off.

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

## Attack simulator

The data-corruption harness that produces M4's labelled training pairs. It runs on Tier F
only — `inject()` raises `PermissionError` on calibration data, because a physics model
calibrated on our own injections would be checking the stream it was fitted to.

```python
from battery_loader import (
    DataSource, AttackFamily, AttackSpec, Window, build_corpus,
    default_plan, inject, tier_f_cells,
)

src = DataSource.auto()
cells = tier_f_cells(src)                       # CALCE_DYNAMIC, NASA_RANDOM, XJTU Batch-5
samples, manifest = build_corpus(src, cells, default_plan())
```

Eleven attack families, expanded from the seven rows of the ARCHITECTURE.md table:

| Family | What it does | Labelled |
|---|---|---|
| `bias` / `ramp` / `scaling` | false data injection: constant, linear, gain error | injected |
| `drift` | slow sqrt-shaped accumulation, shaped like real degradation | sensor_fault |
| `noise` | zero-mean Gaussian noise — a sensor losing precision | sensor_fault |
| `replay` | an earlier healthy window of the same cell, pasted over | injected |
| `spoof` | a fabricated fault: voltage sags, temperature rises, current does not | injected |
| `mask` | hides a genuine fault by smoothing the evidence away | injected |
| `dropout` / `stuck_at` | blanked or frozen channel | sensor_fault |
| `coordinated` | V and I scaled together so `V/I` is preserved — the strongest adversary | injected |

Every corrupted window is emitted beside the untouched window it came from under a shared
`pair_id`, which is what M6's reconstruction error is scored against.

**Magnitude is recorded twice.** `magnitude` is dimensionless — multiples of the channel's
own robust spread — so one sweep means the same thing across three datasets. The manifest
also carries `delta_voltage_V`, `delta_current_A` and `delta_temperature_C`: the change
actually delivered, in physical units, which is what a results table should report.

**[notebooks/attack_simulation_tier_f.ipynb](notebooks/attack_simulation_tier_f.ipynb)**
runs the whole sweep on Kaggle: inventory, a visual catalogue of all eleven families, the
corpus build, and a report of what was actually done — delivered change per family in mV,
mA and °C, written out as `corruption_report.md` beside the data. It corrupts and reports;
detection is a later step.

Full walkthrough: **[ATTACK-SIMULATOR.md](ATTACK-SIMULATOR.md)**.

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

- Compressed dataset from 131GB to 44GB and converted all the file formats into parquet.
- Created architecture of the project.
- Created **`DATASETS.md`** — catalogue of all 14 datasets (44 GB, 11,452 files) with verified schemas
- Created **Trust-tier scheme (T/F/V/C/X)** — partitions datasets so calibration data stays out of attack testing
- Created **`battery_loader` package** — loads all 17 dataset views into one canonical schema in SI units
- Created **Test suite** — 72 tests covering units, schemas, trust-tier enforcement and feature validation

### Week 6

- Created **`attacks.py`** — the attack simulator: ten families, magnitude sweep, paired
  clean/corrupted output, Tier T quarantine enforced inside `inject()`
- Created **`notebooks/attack_simulation_tier_f.ipynb`** — builds the labelled corruption
  corpus on Kaggle from CALCE dynamic, NASA #11 and XJTU Batch-5
- Fixed **XJTU `time_s`** — was unmapped and all-NaN; `relative_time_min` is now converted
  to seconds, which the time-shaped attacks need

### Week 8
- Created **`WEEK-8.md`** — comprehensive technical specification and Kaggle notebook design
  for feature engineering (`features.py`), Tier C genuine degradation harvesting, M1 physics
  calibration (2RC ECM, lumped thermal, Arrhenius kinetics), and M2 baseline bake-off.
- Specifying four turnkey Jupyter notebooks (`02_features_and_tier_c_corpus.ipynb`,
  `03_m1_physics_calibration.ipynb`, `04_m2_baseline_bakeoff.ipynb`) for Kaggle cloud execution.
