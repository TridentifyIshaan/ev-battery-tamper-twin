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

- Redesigned system architecture (revision 2)
- Physics + chemistry model kept off the data path, so corrupted telemetry cannot shift it
- Defined 8 components and two XAI layers (real vs. fabricated fault; where and why)
- Created architecture diagram (SVG + PNG)
- Catalogued all 14 datasets — 41 GB, 11,452 files
- Added trust-tier partitioning to keep calibration data out of attack testing
- Documented Parquet conversion rationale and 5 corpus gaps
- Fixed 142 filenames with `#` and 741 broken Chinese names blocking the Kaggle upload
- Repacked and verified the archive — zero mismatches, full CRC pass
- Built the data loader: all 17 dataset views into one schema (build phase 1 complete)
- Trust tier enforced in code, not by convention
- 72 tests passing; Coulombic efficiency validated within 0.5% of lab values
- Corrected RWTH documentation errors found during testing
- Merged branches, added `.gitignore`, reclaimed 9.1 GB from `.git`

**Next:** `features.py` — SOC, SOH, capacity fade, IR growth, dQ/dV
