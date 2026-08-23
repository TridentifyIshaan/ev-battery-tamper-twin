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

**Architecture — redesigned (revision 2)**
- Replaced the dataset-first plan from the original proposal with a component architecture
- Core idea: physics + chemistry model calibrated offline, never from field telemetry
- An attacker corrupting live data cannot shift its parameters, so disagreement between the physics model and the data-driven model becomes the signal for real vs. fabricated faults
- Defined 8 components: L0 ingestion · M1 physics/chemistry · M2 data-driven · M3 fusion · M4 provenance XAI · M5 diagnostic XAI · M6 repair · L5 cloud platform
- Specified two XAI layers: layer 1 = is the fault real or fabricated; layer 2 = where and why it occurred
- Separated telemetry and command planes (defends the remote-immobilise attack class)
- Added evaluation plan, 9-phase build order, and 5 stated limitations
- Produced architecture diagram in SVG + PNG, replacing an unreadable Mermaid block

**Datasets — documented**
- Catalogued all 14 datasets: ~41 GB, 11,452 files
- Verified column schemas, file counts and structure directly from the files, not the source papers
- Introduced trust-tier partitioning (T/F/V/C/X) so calibration data is quarantined from attack evaluation — without this the security result would be circular
- Mapped every dataset to the components it feeds
- Documented the rationale for converting the corpus to Parquet
- Recorded 5 corpus-level gaps (no real attack data, no pack-level or CAN telemetry, no labelled real faults, EIS and drive-cycle data come from different populations, no second-life data under dynamic load)

**Corpus — prepared for hosting**
- Identified 142 filenames containing `#`, rejected by Kaggle
- Identified 741 files/folders with Chinese names stored without the UTF-8 flag — would have become unreadable *after* a successful upload
- Normalised all names to ASCII in a single extract pass; verified collision-free
- Repacked and verified the archive: 11,452 files, zero size mismatches, full CRC pass on all 41 GB

**Data loader — build phase 1 complete**
- Built the `battery_loader` package: all 17 dataset views load into one canonical schema in SI units
- Canonical columns: `time_s`, `voltage_V`, `current_A`, `temperature_C`, `capacity_Ah`, `cycle_index`
- Trust tier enforced in code; `assert_attackable()` blocks the attack simulator from touching calibration data
- `DataSource.auto()` runs unchanged on Kaggle, a local folder, or the zip
- 72 tests passing against real files, including physical-plausibility checks per chemistry
- Validation gate met: derived Coulombic efficiency matches the lab's own published values within 0.5%

**Corrections and housekeeping**
- Corrected RWTH documentation — it uses dot decimals, not German commas; the real hazard is a units header row at index 0
- Found RWTH holds two different schemas (1,642 cycling + 574 EIS files); registered separately
- Merged all feature branches, leaving only `mainstream`
- Added `.gitignore` for the corpus; reclaimed 9.1 GB a stray `git add -A` had written into `.git`

**Output:** 2,175 lines across 13 files — `ARCHITECTURE.md`, `DATASETS.md`, architecture diagram, `battery_loader` package + test suite

**Next week:** `features.py` — SOC, SOH, capacity fade, internal-resistance growth, dQ/dV, Coulombic efficiency, validated against lab-computed values
