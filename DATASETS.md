# Datasets — Role, Trust Tier, and Component Assignment

Companion to [ARCHITECTURE.md](ARCHITECTURE.md). That document defines the components; this
one assigns the data to them.

All datasets live in `Datasets/` at the repo root (**44 GB, 1 411 cells, 5 913 files**,
untracked — not in git). Every source file has already been converted from its original
format (`.mat`, `.xlsx`, `.csv`, `.txt`) to **Parquet**, preserving original directory names
and column headers. Headers are therefore still in the language of the originating lab
(Chinese for CALB / Na-ion / Zn-ion, German for RWTH).

> **The data is not kept in this repo, and may not be on your machine.** It is hosted on
> Kaggle and pulled down when needed. **Section 7 is the authoritative record** — it holds the
> complete verified inventory, the citation terms each source requires, and the exact steps to
> rebuild `Datasets/` from nothing. Everything in this document was read off the actual files
> while they were present; it does not depend on them still being there.

**Why everything was converted to Parquet.** The sources arrived as MATLAB `.mat`, Excel
`.xlsx`, `.csv`, and `.txt` — four formats needing four different readers, several of them
slow. Parquet solves four concrete problems here:

- **Excel could not hold this data.** A Farasis cell is ~17.9 M rows; `.xlsx` caps at
  ~1.05 M rows per sheet. The largest files were not merely slow in their original format,
  they were unrepresentable.
- **Columnar reads.** Parquet stores each column separately, so loading just voltage and
  current from a 12 GB dataset does not read temperature, energy, and twenty other columns
  off disk. On ISU-ILCC and Farasis this is the difference between minutes and seconds.
- **Types survive.** CSV and `.txt` re-parse every number from text on each load, which is
  both slow and where silent type errors creep in. Parquet stores real dtypes once.
- **Streaming.** Row-group structure lets files larger than memory be processed in chunks —
  necessary for the four datasets that exceed 4 GB.

One format also means the loader needs one reader, not four, which is what makes a single
canonical schema across fourteen labs practical at all.

**Filenames were normalised to ASCII for hosting.** Kaggle rejects `#` in filenames, and the
archive stored its Chinese names without the UTF-8 flag, so they arrived as mojibake on any
other machine. Both were fixed at extraction time:

| Original | Now | Affected |
|---|---|---|
| `CY45-05_1-#10.parquet` | `CY45-05_1-10.parquet` | 142 Tongji files |
| `0度` … `45度` | `0degC` … `45degC` | CALB temperature folders |
| `我的设备` | `MyDevice` | Zn-ion cell folders |
| `记录.parquet` / `循环.parquet` / `测试信息.parquet` | `record.parquet` / `cycle.parquet` / `test_info.parquet` | Zn-ion, CALB |

Renaming was verified collision-free. **Only file and folder names changed — column headers
inside the files are untouched**, so the Chinese and German headers documented below are
still exactly what you will read. Note that source papers refer to Tongji cells with the `#`
(e.g. `CY25-05_1-#11`); drop it when matching against these files.

Every file count, folder name, column name, and row count below was read directly off the
files on disk.

---

## 1. Two axes: trust tier and component

The architecture changed what matters about a dataset. It is no longer just *"what can this
predict?"* but **"is this data allowed to touch the trust anchor?"**

Model M1 (physics + chemistry) is our independent reference precisely because it is
calibrated on data an attacker cannot reach. That property is only real if we enforce it in
our own experiments. Hence a hard partition:

### Trust tiers

| Tier | Meaning | Rule |
|---|---|---|
| **T — Trusted calibration** | Fits M1's physical and chemical parameters | **Quarantined.** Never corrupted by the attack simulator, never used to evaluate the security claim. Treated as the offline lab bench. |
| **F — Field simulation** | Stands in for live vehicle telemetry | The attack simulator operates here. Dynamic, realistic load profiles. |
| **V — Validation & generalization** | Held-out evaluation of M2/M3 | Never seen in training. |
| **C — Control** | Genuine degradation that must *not* be flagged as an attack | The false-positive test set for M4. |
| **X — Transfer** | Non-Li chemistries | Reported separately from headline results. |

> **The quarantine is the experiment.** If a dataset calibrates M1 *and* also carries the
> injected attacks used to test M4, the security result is circular and a reviewer will say
> so. Enforce the split in code — a `TRUST_TIER` constant in the loader, not a convention.

### Component assignment at a glance

| Dataset | Size | Tier | M1 physics | M2 data | M3 fusion | M4 provenance | M5 diagnosis | M6 repair |
|---|---|---|:--:|:--:|:--:|:--:|:--:|:--:|
| CALCE (OCV) | 12 MB | **T** | ● | | | | ● | ● |
| Tongji impedance | (in 1.3 GB) | **T** | ● | | | | ● | |
| NASA #5 impedance | (in 976 MB) | **T** | ● | | | | ● | |
| Oxford | 251 MB | **T** | ● | ○ | | | ● | ● |
| CALB | 78 MB | **T**/X | ● | | | | ● | |
| CALCE (DST/FUDS/US06) | 12 MB | **F** | | | ○ | ● | | ● |
| NASA #11 | 976 MB | **F** | | | ○ | ● | | ● |
| XJTU Batch-5 (RW) | (in 1.3 GB) | **F** | | ○ | ○ | ● | | ● |
| Stanford | 6.7 GB | **V** | | ● | ● | | ● | |
| HUST | 861 MB | **V** | | ● | ● | | | |
| Tongji (cycling) | 1.3 GB | **V** | ○ | ● | ● | | ● | |
| XJTU Batch-1–4,6 | 1.3 GB | **V** | ○ | ● | ● | | ● | |
| ISU-ILCC | 12 GB | **V** | ○ | ● | ● | | ● | |
| Farasis | 9 GB | **V** | ● | ● | ● | | ● | ● |
| SDU | 4.2 GB | **C** | | ○ | ● | ● | ● | |
| RWTH | 4.8 GB | **C** | ○ | | | ● | ● | |
| Na-ion | 133 MB | **X** | | ○ | | | | |
| Zn-ion | 1.0 GB | **X** | | ○ | | | | |
| *— Battery Archive additions —* | | | | | | | | |
| SNL LFP | 293 MB | **C** | | ○ | ● | ● | ● | |
| UL-Purdue | 121 MB | **C** | | ○ | ● | ● | ● | |
| SNL NMC | 202 MB | **V** | | ● | ● | | ● | |
| SNL NCA | 101 MB | **V** | | ● | ● | | ● | |
| Michigan Formation | 335 MB | **V** | | ● | ● | | ○ | |
| Michigan Expansion | 87 MB | **V** | | ● | ○ | | | |
| HNEI | 140 MB | **V** | | ● | ○ | | | |
| CALCE (Battery Archive) | 61 MB | **V** | | ● | ○ | | | |

● primary · ○ secondary

---

## 2. What each component needs, and what supplies it

### M1 — Physics + Chemistry Model *(Tier T — quarantined)*

M1 is formula-driven, but its parameters still need one-time calibration. Each sub-model has
a specific data requirement, and the corpus is chosen to satisfy each:

| M1 parameter | Requires | Source |
|---|---|---|
| **OCV–SOC curve** | low-rate / incremental OCV characterisation | **CALCE** `12_2_2015_Incremental OCV test_SP20-1` and `-3` (~64 k rows/channel); **Oxford** `*_OCV{ch,dc}.parquet` (40 mA pseudo-OCV) |
| **`R0` ohmic resistance** | DC pulse or current-step response | **Farasis** `dcr_pulse`, `dcr_post_pulse`; **CALB** `DCIR(mΩ)`; **SDU** `Internal_Resistance(Ohm)` |
| **`Rct`, `R1C1`/`R2C2`** | EIS across frequency | **Tongji** `Impedance raw data and fitting data/` (191 files, already fitted to 1RCPE/2RCPE equivalent circuits); **NASA #5** `impedance_len*.parquet`; **RWTH** `TBA_BOL_P2_EIS` procedures |
| **Thermal `hA`, `mc`** | temperature response under known current | **Oxford** (`T` at 40 °C fixed ambient), **XJTU** (`temperature_C`), **Farasis** (`temp`), **Stanford** (`temperature_*`) |
| **Arrhenius `Ea`, SEI rate** | capacity fade at multiple temperatures | **CALB** (5 ambient temperatures: −10/0/25/35/45 °C), **Tongji** (25/35/45 °C at fixed C-rate) |
| **Cycle-fade vs. C-rate/DOD** | fade at multiple rates | **Tongji** (0.25C/0.5C/1C), **XJTU** Batch-1 vs. Batch-2 (2C vs. 3C) |

**Why Tongji's impedance folder is the single most valuable asset for M1.** It is the only
source that gives raw EIS *and* the fitted equivalent-circuit parameters together — 191 files
across `NCA battery/`, `NCM battery/`, `NCM+NCA battery/`, columns `Data: Frequency, Data: Z',
Data: Z'', Fit: Frequency, Fit: Z', Fit: Z''`. Per `Short discription.txt`, cycle number =
`(X-1)*25` for NCA and `(X-1)*50` for NCM/NCM+NCA, with one representative cell per condition.
This directly supplies `R0`/`Rct` and, tracked across cycles, the resistance-growth curve that
M1c's SEI model must reproduce.

**CALB is the chemistry-kinetics workhorse**, despite being the second-smallest dataset. Five
ambient temperatures spanning −10 °C to 45 °C is exactly the spread an Arrhenius fit needs,
and the −10 °C cells are where lithium plating onset can be checked. It also ships
**pre-computed `dQ/dV(mAh/V)` and `DCIR(mΩ)`**, so our own derived features can be validated
against the tester's.

> **Quarantine consequence:** CALCE presents a conflict. Its OCV folders are Tier T (M1
> calibration) while its DST/FUDS/US06 folders are Tier F (attack substrate). These are
> different cells and different tests, so the split is legitimate — but it must be enforced
> at folder granularity in the loader, and stated explicitly in the paper.

### M2 — Data-Driven Model *(Tier V)*

| Need | Dataset |
|---|---|
| **Primary training** | **Stanford** — 140 cells, `summary.parquet` is a 16-column ready-made per-cycle feature table |
| **RUL labels, free** | **HUST** — 77 cells, `summary.parquet` carries `rul` already computed |
| **Scale / held-out** | **ISU-ILCC** — 238 cells (Release 1.0) + 13 (Release 2.0), with `capacity_fade` and `q_interp` as pre-computed targets |
| **Richest feature set** | **Farasis** — 1 Hz telemetry with *measured* SOC, temperature, DCR, and energy throughput |
| **Protocol diversity** | **XJTU** — 55 cells, 6 protocols (2C, 3C, R2.5, R3, random-walk, satellite) |
| **Chemistry ablation** | **Tongji** — NCA (66) / NCM (55) / NCM+NCA (9), same lab, same protocol family |

**Long-sequence models (Mamba/S4) need long sequences.** Farasis (~17.9 M rows/cell at 1 Hz),
XJTU (~2.7 M rows), and Tongji (~890 k rows) are where a state-space model can actually
demonstrate its scaling advantage over attention. Stanford's voltage-interpolated
`cycles_interpolated.parquet` gives every cycle identical length — convenient for batching,
but it discards the irregular timing that makes the long-sequence case interesting. Use both.

### M3 — Fusion *(Tier V)*

Residual fusion needs datasets where M1 can actually run, which means **temperature must be
present**. This is a hard constraint and it eliminates several otherwise-good datasets:

| Feature | Available | **Missing** |
|---|---|---|
| Voltage, current, capacity | all | — |
| **Temperature** | NASA, Stanford, Oxford, SDU, XJTU, Farasis, CALB, RWTH | **HUST, Tongji, CALCE, Na-ion, Zn-ion** |
| **Internal resistance** (measured) | Stanford, SDU, Farasis, CALB | NASA, Oxford, HUST, Tongji, XJTU |
| **Impedance / EIS** | Tongji, NASA #5, RWTH | all others |
| dQ/dV | CALB precomputed; derivable elsewhere | — |
| Coulombic efficiency | Zn-ion precomputed; derivable elsewhere | — |

**Full-fusion evaluation set** (temperature *and* internal resistance both present):
**Stanford, SDU, Farasis** — plus **XJTU** and **CALB** where derived resistance suffices.
M1's thermal sub-model cannot run on HUST, Tongji cycling, or CALCE at all, so fusion results
on those are limited to the electrochemical and degradation terms. Say which is which when
reporting.

### M4 — XAI Layer 1: Provenance *(Tiers F and C)*

This is where the project's central claim is tested, and it needs two things: a realistic
substrate to attack, and genuine degradation that must survive un-flagged.

**Attack substrate (Tier F)** — dynamic load, because injecting a bias into a constant-current
cycle is trivially detectable and would inflate our detection rate:

- **CALCE `SP2_25C_FUDS/`** — Federal Urban Driving Schedule, urban EV accel/decel, 50 % and
  80 % SOC. Primary FDI target.
- **CALCE `SP2_25C_US06/`** — highway, high-power draw. Thermal-injection target.
- **CALCE `SP2_25C_DST/`** — Dynamic Stress Test. General dynamic baseline.
- **NASA #11 Randomized Battery Usage** — 84 files, 7 regimes (uniform discharge / uniform
  charge-discharge / uniform variable-charge / skewed-high / skewed-low, at room temp and
  40 °C), random-walk current. **The hardest and most important case:** it forces M4 to
  separate malicious injection from legitimate load variance. `step_index.parquet`
  (`step_idx, comment, type, date, n_samples`) labels every segment, which is what lets
  attacks be scoped to specific operations.
- **XJTU `Batch-5/RW_battery-*`** — a second, independent random-walk source. Necessary to
  show the detector is not tuned to NASA's specific noise characteristics. XJTU also carries
  temperature, which NASA #11 has and CALCE lacks — so it is the only Tier F dataset
  supporting the full M1 constraint set including the thermal check.

**Genuine-degradation controls (Tier C)** — the false-positive test, and the number reviewers
will scrutinise hardest:

- **SDU** — 86 cells with paired `Primary_use_phase/` and `Second_life_phase/` files under
  matching IDs. A second-life cell looks abnormal against a first-life baseline but is not
  under attack. If M4 flags these, it is useless in the field.
- **RWTH** — 48 cells with `BOL Part 1` → `ZYK` (cycling) → `EOL Test` phases on the same
  cell. End-of-life behaviour is genuinely extreme and genuinely real.
- **Clean-baseline pairing:** every attack run is paired with the same cells un-attacked.
  NASA #5 and Oxford serve as the clean references.

**On the sensor-drift attack specifically:** slow bias accumulation is deliberately designed
to mimic genuine degradation, so SDU and RWTH are not just controls — they define the
decision boundary M4 has to get right. The M1 consistency vector is what should break the
tie, since drift violates cross-sensor coherence while real degradation does not.

### M5 — XAI Layer 2: Diagnosis *(Tiers T and V)*

M5's distinguishing feature is physics-parameter attribution, which requires ground truth for
the parameters it attributes to:

- **Tongji impedance + NASA #5 impedance** — if SHAP says the model keys on internal
  resistance, measured charge-transfer resistance must move the same way. This is the check
  that turns an attribution into a mechanism.
- **Farasis `rpt_data`** — `capacity loss (%)` and `dcr increase (%)` are *directly recorded*
  per RPT. Ready-made ground truth for "capacity fade vs. resistance growth" attribution.
- **CALB** — pre-computed `dQ/dV` validates differential-voltage attribution.
- **ISU-ILCC `rpt/`** — periodic diagnostic tests interleaved with cycling (`cycle_idx, Q, V,
  t, E, I`), plus `capacity_fade/` (`Time, Capacity`) and `q_interp/` (1 000 points ×
  `rpt_0…rpt_N`). Directly relevant to the diagnostic-free onboard assessment thread.
- **SDU** — explanation stability under sparse, degraded second-life cycling.

### M6 — Physics-Constrained Repair *(Tier F, evaluated against Tier T)*

Repair is evaluated by corrupting data whose clean version we hold, then measuring
reconstruction error against that known ground truth. Every Tier F dataset serves, with
CALCE OCV and Oxford providing the smooth, well-characterised references that make
reconstruction error interpretable. Farasis is valuable here because its *measured* SOC gives
an independent check on whether physics-based SOC reconstruction is actually correct rather
than merely self-consistent.

---

## 3. Dataset reference

### NASA — `Datasets/NASA/` (976 MB) — Tiers T, F

**`5. Battery Data Set/`** — 170 Parquet files across 6 aging campaigns
(`BatteryAgingARC-FY08Q4`, `_25-44`, `_45_46_47_48`, `_49_50_51_52`, `_53_54_55_56`).
Per battery folder (e.g. `B0052/`):

| File | Columns |
|---|---|
| `charge.parquet` | `cycle_idx, Voltage_measured, Current_measured, Temperature_measured, Current_charge, Voltage_charge, Time` |
| `discharge.parquet` | `cycle_idx, Voltage_measured, Current_measured, Temperature_measured, Current_load, Voltage_load, Time` |
| `impedance_len*.parquet` | `cycle_idx, Sense_current_re/im, Battery_current_re/im, Current_ratio_re/im, Battery_impedance_re/im` |
| `cycle_index.parquet` | cycle-level index |

18650 cells, CC-CV charge, CC discharge, EOL at 30 % fade. Original `README*.txt` preserved.
→ **M1** (impedance), **M5** (attribution anchor), clean control for M4.

**`11. Randomized Battery Usage Data Set/`** — 84 files under `<regime>/data/Matlab/RW<n>/`:
`steps.parquet` (`step_idx, time, relativeTime, voltage, current, temperature`, ~8.6 M rows),
`step_index.parquet` (`step_idx, comment, type, date, n_samples`), `info.parquet`
(`procedure, description`).
→ **M4** primary attack substrate.

### Stanford / MIT (Severson) — `Datasets/Stanford/` (6.7 GB) — Tier V

**`Data-driven prediction of battery cycle life…/`** — 140 cell folders (A123 LFP 18650):
- `cycles_interpolated.parquet` — `voltage, current, internal_resistance, temperature, charge_capacity, discharge_capacity, cycle_index, step_type` (~982 k rows, voltage-interpolated to uniform length)
- `summary.parquet` — `cycle_index, discharge_capacity, charge_capacity, discharge_energy, charge_energy, dc_internal_resistance, temperature_maximum/average/minimum, date_time_iso, energy_efficiency, charge_throughput, energy_throughput, charge_duration, time_temperature_integrated, paused`
- `meta.json` — charging policy metadata

**`Closed-loop optimization…/`** — 5 batches (`oed_0..3`, `batch9`), 706 files, extra
`test_time` column.
→ **M2** primary training, **M3** full fusion (temperature + IR both present).

### CALCE — `Datasets/CALCE/` (12 MB) — Tiers **T and F (split!)**

INR 18650-20R at 25 °C. Twenty files, Arbin schema: `Data_Point, Test_Time(s), Date_Time,
Step_Time(s), Step_Index, Cycle_Index, Current(A), Voltage(V), Charge_Capacity(Ah),
Discharge_Capacity(Ah), Charge_Energy(Wh), Discharge_Energy(Wh), dV/dt(V/s),
Internal_Resistance(Ohm), Is_FC_Data, AC_Impedance(Ohm), ACI_Phase_Angle(Deg)`

| Folder | Tier | Use |
|---|---|---|
| `12_2_2015_Incremental OCV test_SP20-1`, `-3` | **T** | M1 OCV–SOC curve |
| `SP2_25C_FUDS/` (50 %, 80 % SOC) | **F** | M4 primary FDI target |
| `SP2_25C_US06/` (50 %, 80 % SOC) | **F** | high-power / thermal injection |
| `SP2_25C_DST/` (50 %, 80 % SOC) | **F** | dynamic baseline |

**Two caveats.** `Internal_Resistance`, `AC_Impedance`, and `ACI_Phase_Angle` are all-zero
`int8` placeholders — present but never populated; IR must be derived from current steps.
And there is **no temperature column**, so M1's thermal consistency check cannot run on CALCE.
That is why XJTU Batch-5 is needed alongside it in Tier F.

### Oxford — `Datasets/Oxford/` (251 MB) — Tier T

8 Kokam SLPB533459H4 pouch cells, 740 mAh, 40 °C, CC-CV charge + Artemis urban drive-cycle
discharge, characterised every 100 cycles.
- `Oxford_Battery_Degradation_Dataset_1/` — 2 076 files, `Cell<n>_cyc<NNNN>_{C1ch,C1dc,OCVch,OCVdc}.parquet`, each `t, v, q, T` (s, V, mAh, °C). `C1` = 1C, `OCV` = 40 mA pseudo-OCV.
- `ExampleDC_C1/` — 2 files, first cycle only. **The smoke-test file** — develop loaders here.
- `Readme.txt` — original data dictionary.
→ **M1** (pseudo-OCV + thermal at fixed ambient), **M6** reference.

### HUST — `Datasets/HUST/` (861 MB) — Tier V

77 cell folders (`1-1`…`10-8`): `data.parquet` (`Status, Cycle number, Current (mA),
Voltage (V), Capacity (mAh), Time (s), cycle`, ~1.16 M rows) and `summary.parquet`
(`cycle, rul, dq`).
→ **M2** — fastest path to a first RUL baseline, since `rul` is pre-labelled.
**No temperature**, so M1's thermal term and full M3 fusion are unavailable here.

### Tongji — `Datasets/Tongji/` (1.3 GB) — Tiers T (impedance) and V (cycling)

| Folder | Cells | Chemistry |
|---|---|---|
| `Dataset_1_NCA_battery/` | 66 | NCA |
| `Dataset_2_NCM_battery/` | 55 | NCM |
| `Dataset_3_NCM_NCA_battery/` | 9 | NCM+NCA |

Filenames encode condition: `CY<temp>-<C-rate>_<n>-<cell>`. Columns (BioLogic): `time/s,
control/V/mA, Ecell/V, <I>/mA, Q discharge/mA.h, Q charge/mA.h, control/V, control/mA,
cycle number`. No temperature channel.

`Impedance raw data and fitting data/` — 191 files, three chemistry folders, columns
`Data: Frequency, Data: Z', Data: Z'', Fit: Frequency, Fit: Z', Fit: Z''`. Cycle number =
`(X-1)*25` (NCA) or `(X-1)*50` (NCM, NCM+NCA); one representative cell per condition.
→ Impedance = **M1/M5** Tier T. Cycling = **M2/M3** Tier V.

### XJTU — `Datasets/XJTU/` (1.3 GB) — Tiers F (Batch-5) and V

55 cells, 6 batches. Each cell folder: `data.parquet` with `entry_idx, system_time,
relative_time_min, voltage_V, current_A, capacity_Ah, power_Wh, temperature_C` (≤2.7 M rows).

| Batch | Cells | Protocol | Tier |
|---|---|---|---|
| `Batch-1` | 8 | 2C | V |
| `Batch-2` | 15 | 3C | V |
| `Batch-3` | 8 | R2.5 | V |
| `Batch-4` | 8 | R3 | V |
| `Batch-5` | 8 | **random walk** | **F** |
| `Batch-6` | 8 | simulated satellite | V |

`Temperature_Compensation_Data/Temperature_Compensation.parquet` (`entry_idx, temperature`,
6.94 M rows) joins on `entry_idx`; `scalars.parquet` alongside.
`Data Introduction-English.pdf` is the official description.
→ **Batch-5 is the only Tier F dataset with temperature**, making it the sole attack substrate
where M1's full constraint set — including the thermal-inertia check — can be exercised.
Batches 1–2 give a clean 2C-vs-3C ablation for M5.

### ISU-ILCC — `Datasets/ISU-ILCC/` (12 GB, 3 769 files) — Tier V

Releases `1.0` (238 cells) and `2.0` (13). Four parallel views per cell (`G<group>C<cell>`):

| View | Content |
|---|---|
| `cycling/<rel>/<cell>/` | `summary_n<N>.parquet` (`capacity_charge, capacity_discharge`), `start_stop_time.parquet`, `time_series_charge.parquet`, `time_series_discharge.parquet`, `QV_discharge.parquet` |
| `rpt/<rel>/<cell>/` | `QV_charge_C_2.parquet` etc. — `cycle_idx, Q, V, t, E, I` |
| `capacity_fade/<rel>/<cell>.parquet` | `Time, Capacity` |
| `q_interp/<rel>/<cell>.parquet` | 1 000 points × `rpt_0…rpt_N` |

`Valid_cells.csv` lists QC-passing cells — **filter on it before loading**. Docs:
`README_V2.0.pdf`, `process_data.py`, `rpt/Example_Load_Matlab.m`.
→ **M2/M3** large-scale held-out validation; **M5** RPT structure.

### RWTH-Aachen — `Datasets/RWTH-2021-04545_818642/` (4.8 GB) — Tier C

2 216 files in a flat `Rohdaten/`, 48 Sanyo cells. **The filename is the metadata**,
`=`-delimited:

```
e production=ep sanyo 020=ZYK=Massenalterung=2013-04-25 095340=TBA_CUv2=TS016262  Format01=Kreis 5-075.parquet
                    ^cell    ^phase              ^timestamp        ^procedure
```

Phases: `BOL Part 1`, `BOL Part 2`, `ZYK` (cycling), `EOL Test`. Procedures include
`TBA_BOL_P2_EIS` (impedance) and `TBA_Zyk`/`TBA_CUv2`/`TBA_CHA`.

German columns: `Schritt`, `Zustand`, `Zeit`, `Programmdauer`, `Schrittdauer`, `Zyklus`,
`Zyklusebene`, `Prozedur`, `Prozedurebene`, `AhAkku`, `AhLad`, `AhEla`, `AhStep`, `Energie`,
`WhStep`, `Spannung` (voltage), `Strom` (current), `Temp1`.

**Loading warnings (both verified against the files, not assumed).** `Spannung`, `Strom`,
`Temp1`, and all `Ah*` columns are stored as **strings** — but with ordinary dot decimals, so
no locale conversion is needed. What does need handling is that **row 0 of every file is a
units header** (`V`, `A`, `Ah`, `TBAC1`), which silently corrupts any aggregate if left in.
Second, the 2 216 files hold **two different schemas**: 1 642 cycling files with the columns
above, and 574 EIS files with `StartFreq`, `ActFreq`, `Zreal1`, `Zimg1`, `Betrag`, `Phase`
instead. The loader registers these separately as `RWTH` and `RWTH_EIS`.
→ **M4** genuine-extreme-degradation control (EOL is real, not an attack); EIS procedures
secondary for M1.

### Farasis — `Datasets/Farasis/` (9 GB) — Tier V (+T for DCR)

123 cells, 37 groups, 8 types (`PA-b1/b2/b3`, `PB-b1/b2`, `PC-b1/b2`, `PD`).
- `raw_data/<type>/<NNN>_single_parquet_with_soc_and_corrections.parquet` — 1 Hz, ~17.9 M rows/cell: `time_stamp, del_time, current (A), voltage (V), step_no, temp, source, rpt, soc, cv_hold, net_thrgh_ah, total_chg_thrgh_ah_rounded, total_dischg_thrgh_ah_rounded, total_energy_thrgh_kwh_rounded`
- `rpt_data/<type>/<NNN>_dchg_cap_rpt.parquet` — `RPT Number, time_stamp, discharge_cap, dcr_pulse, dcr_post_pulse, time_stamp_dcr, capacity loss (%), dcr increase (%)`
- `number_relationship/Sheet1.parquet` — `cell index, group index, efc life, Cell Type`
- `readme.txt`, `Parquet_analysis.py` (official loading example)

**The richest dataset in the corpus** — SOC, temperature, DCR, and energy throughput are all
*measured*, not derived. That makes it the reference for validating our own feature
engineering, and the independent check on M6's SOC reconstruction.

**Split by `group index`, not by cell** — cells within a group are near-identical siblings by
design, so cell-level splitting still leaks.
**Caveat:** seven mission-profile cells had proprietary cycling segments removed (files marked
`_updated`); only RPT-adjacent raw data remains. Their cycle counts are not complete.

### SDU — `Datasets/SDU/` (4.2 GB) — Tier C

86 cells, each present in both phases under matching IDs:
`Primary_use_phase/<n>.parquet` (~728 k rows), `Second_life_phase/<n>.parquet` (~504 k rows).
Columns: `Test_Time(s), Step_Time(s), Cycle_Index, Step_Index, Current(A), Voltage(V),
Charge_Capacity(Ah), Discharge_Capacity(Ah), Charge_Energy(Wh), Discharge_Energy(Wh),
Internal_Resistance(Ohm), Aux_Temperature_1(C), Battery_ID, Protocol_ID`

The only dataset with a paired first-life → second-life trajectory for the *same physical
cell*. Two jobs: **M4's most important false-positive control** (a second-life cell looks
anomalous but is not attacked), and **M3/M5** second-life SOH under sparse cycling.
Carries both temperature and measured internal resistance — full M1 support.
**Keep both phases of a cell on the same side of any split.**

### CALB — `Datasets/CALB/` (78 MB) — Tier T (+X)

30 cells by ambient temperature: `-10degC` (2), `0degC` (8), `25degC` (2), `35degC` (14), `45degC` (4).
Each cell folder (`B182`, `T25-1`, …):

| File | Level | Key columns |
|---|---|---|
| `record.parquet` | sample | `时间` time, `电流(A)`, `电压(V)`, `容量(Ah)`, `功率(W)`, **`dQ/dV(mAh/V)`**, `接触电阻(mΩ)` |
| `step.parquet` | step | `工步类型` step type, **`DCIR(mΩ)`**, start/end/median voltages, T1/T2 aux temps |
| `cycle.parquet` | cycle | `充电容量(Ah)`, `放电容量(Ah)`, `充放电效率(%)` CE, `容量保持率(%)` retention, T1/T2 max/min temps |

`CALB_Battery data description.parquet` — cell spec sheet (`Battery type, Format, Positive
electrode, Negative electrode, Electrolyte, Manufacturer, Nominal capacity(Ah), working
ambient temperature, charge/discharge current(C), cutoff voltages, cycling SOC interval(%),
Operating condition description`). `overall_CALB_cycling_data/` — per-temperature summaries (`-10_cycle.parquet` etc.).

→ **M1c chemical kinetics.** Five ambient temperatures is the Arrhenius spread; −10 °C cells
probe lithium-plating onset. Pre-computed `dQ/dV` and `DCIR` validate our derived features.

### Na-ion — `Datasets/NAion/` (133 MB) — Tier X

Two layouts: 60 flat `270040-<batch>-<cell>-<n>.parquet` (`循环号, 时间(hh:mm:ss),
总时间(hh:mm:ss), 电流(A), 电压(V), 充电容量(Ah), 放电容量(Ah)`), and 10 folders
`<capacity>-<temp>_<timestamp>_DefaultGroup_*/` with `Record.parquet` (`Cycle, TestTime,
Voltage/V, Current/A, Capacity/Ah, SysTime`) and `Cycle.parquet`.
**Caveat:** capacity columns in the flat files are **strings**, and times are `hh:mm:ss`
strings rather than durations. No temperature.

### Zn-ion — `Datasets/ZNion/` (1.0 GB) — Tier X

160 cells in 3 batches (97 / 51 / 12). Per cell: `record.parquet` (`循环序号, 测试时间, 电压/V,
电流/mA, 容量/mAh, 比容量/mAh/g, 测试名称`), `cycle.parquet` (`循环序号, 充电容量/mAh,
放电容量/mAh, 充电比容量/mAh/g, 放电比容量/mAh/g, **库伦效率/%**`), `test_info.parquet`.

→ Both are mAh-scale coin/pouch cells, not EV cells. They answer *"is the method
chemistry-agnostic?"*, not *"does it work on an EV pack?"* — and critically, **M1's chemistry
sub-model does not transfer to them**: SEI kinetics are Li-ion-specific, and Na-ion and Zn-ion
degrade by different mechanisms. Transfer results test M2/M3 only, unless M1c is re-derived
per chemistry. That is a substantial piece of work and should be scoped as future work, not
assumed. Zn-ion's precomputed `库伦效率/%` is a free check on our CE implementation.

### Battery Archive — `Datasets/BatteryArchive/` (1.1 GB Parquet) — Tiers C, V

Nine zips obtained directly from Battery Archive; **seven ingested, two not**. Unlike the
fourteen labs above these share one standardised schema already in A / Ah / V / °C, so they
need one adapter (`batteryarchive`) and no unit scaling. 188 cells, 76.7 M rows, converted in
79 s.

Every file carries exactly these columns — verified across all 384 CSVs, with **zero
non-standard columns anywhere**:

`Date_Time, Test_Time (s), Cycle_Index, Current (A), Voltage (V), Charge_Capacity (Ah),
Discharge_Capacity (Ah), Charge_Energy (Wh), Discharge_Energy (Wh),
Environment_Temperature (C), Cell_Temperature (C)`

| Source | Tier | Cells | Rows | dt (median) | Temp | Notes |
|---|:--:|--:|--:|--:|:--:|---|
| SNL LFP | **C** | 30 | 12.2 M | 120 s | ✅ | 15/25/35 °C × 0-100/20-80/40-60 % DOD × rate |
| UL-Purdue | **C** | 22 | 5.9 M | 1 s | ✅ 21/22 | N/R × 10/15/20 × OV/NA/EX grid at 23 °C |
| SNL NMC | V | 32 | 7.9 M | 10 s | ✅ | same matrix as SNL LFP |
| SNL NCA | V | 24 | 3.8 M | 10 s | ✅ | same matrix as SNL LFP |
| Michigan Formation | V | 40 | 24.7 M | 10 s | ❌ | varied formation protocol; largest of these |
| Michigan Expansion | V | 18 | 9.2 M | 10 s | ❌ | **no expansion channel — see below** |
| HNEI | V | 14 | 9.1 M | 12 s | ❌ | NMC-LCO 18650 at 25 °C |
| CALCE (BA) | V | 7 | 3.9 M | 30 s | ❌ | CX2 prismatic LCO at 25 °C |

**Temperature is declared by every source and populated by only two.** All nine ship both
`Cell_Temperature (C)` and `Environment_Temperature (C)`; only SNL (all three, cell *and*
ambient) and UL-Purdue (cell only, 21 of 22 cells) contain any values. The rest are present
and entirely empty. The `temperature` capability flags were set from the measured fill rate,
not from the schema — **trusting the header here would hand M1's thermal sub-model a column
of NaN and fit a plausible, wrong `hA`.**

**Michigan Expansion contains no expansion data.** It was originally slated as the most
valuable of the nine, on the strength of a mechanical channel an electrical-bus attacker
cannot spoof. The zip does not have one: Battery Archive republishes only the standard
11-column schema. What is actually there is 18 NMC pouch cells of V/I/Q at 10 s with no
temperature — ordinary Tier V material. **The thickness channel exists only in the University
of Michigan source release (Deep Blue Data), not in Battery Archive.** Fetch it from there if
the cross-modal check matters.

**Not ingested — Oxford.** Battery Archive's Oxford *is* Oxford Degradation Dataset 1, already
held at `Datasets/Oxford/`. `tools/ingest_batteryarchive.py` skips it by name.

**Registered separately — CALCE.** Verified distinct: Battery Archive's is CX2-16/CX2-25
**prismatic LCO**, ours is **INR18650-20R**. Different cell format and chemistry. It is written
to `BatteryArchive/CALCE/` and registered as `CALCE_BA`, so the **T/F folder split at
`Datasets/CALCE/` is never disturbed.**

**Data quality.** Across 76.7 M rows, **64 rows** fall outside their cell's physical voltage
band — 0.00008 %, isolated sensor glitches. Note that a generic 2.0–4.4 V window is the wrong
test for these: SNL NMC discharges to a 1.999 V cut-off, so a naive band flags ~20 k
legitimate end-of-discharge points across all 32 cells. Use per-set bands. One real defect:
HNEI cell `..._0.5-1.5C_m` ships a **zero-row** timeseries file and is excluded in the
registry, since it would otherwise enter a split as a cell with no data.

**Pipeline.**

```bash
python tools/ingest_batteryarchive.py --zips <folder of zips> --out . --dry-run
```

```bash
python tools/ingest_batteryarchive.py --zips <folder of zips> --out .
```

```bash
python tools/check_duplicates.py --fingerprint
```

The dry run reports every header seen and every header it could not place — an unmapped
column is a channel silently lost, so read it before trusting the conversion.

**De-duplication result: 0 confirmed duplicates, 0 suspects** across all 25 datasets.
`check_duplicates.py` compares cells by normalised capacity-fade trajectory, which survives
decimation and re-export; where a cell has too few cycles for a fade curve it falls back to
the voltage-vs-normalised-capacity curve. It fails loudly if a Tier T cell also appears
outside Tier T.

**69 pairs came back inconclusive, and all of them involve `Farasis`, `NASA_AGING`, or
`NASA_RANDOM`.** Those three map neither `capacity_Ah` nor `cycle_index` to a canonical
column, so no identity curve can be built for them and no pair involving them can be
*cleared* — this is "we cannot tell", not "these are duplicates". Mapping those columns in
`registry.py` would close the gap and is the single highest-value follow-up for the loader.

> **`archive.zip` needs Python's `zipfile`, not the system `unzip`.** macOS `unzip` stops
> silently at ~4 GB on this zip64 archive and still exits 0 — it extracted 3 of 14 datasets
> and reported success.

---

## 4. Cross-cutting engineering notes

**Units are inconsistent.** Current in A (NASA, CALCE, XJTU, Farasis, CALB, Na-ion) and mA
(HUST, Tongji, Zn-ion). Capacity in Ah (most) and mAh (HUST, Oxford, Tongji, Zn-ion).
Normalise once, in the loader. **M1 is a physics model — a unit error here is not a degraded
prediction, it is a wrong one**, and it will silently invalidate every downstream residual.

**String-typed numerics.** RWTH (all measurement columns, plus a units row at index 0) and
Na-ion (capacity columns, and `hh:mm:ss` strings for time). Cast explicitly; a silent `NaN`
becomes a silently degraded model.

**Placeholder columns.** CALCE's `Internal_Resistance`, `AC_Impedance`, `ACI_Phase_Angle` are
`int8` zeros. Check for constant-zero columns before trusting any channel — especially
important for M1, which will happily fit parameters to a column of zeros.

**Non-ASCII headers.** CALB, Na-ion, Zn-ion (Chinese); RWTH (German). Keep one translation map
in the loader — do not rename files on disk, since original names are the link back to each
source paper's documentation.

**Size discipline.** ISU-ILCC (12 GB), Farasis (9 GB), Stanford (6.7 GB), RWTH (4.8 GB) exceed
memory. Use Parquet column projection and row-group streaming; cache derived per-cycle feature
tables. `Datasets/` is untracked and `Datasets.zip` (41 GB) is the archive — neither belongs
in git.

**Splitting rules.**
- Split by **cell**, never by cycle.
- **Oxford is a trap here.** `list_cells` derives its cell id from the filename, so Oxford
  reports **2 076 "cells"** — one per `Cell<n>_cyc<NNNN>_*` file — when there are only 8
  physical cells. Splitting on that id puts the same physical cell on both sides. Group on
  the `Cell<n>` prefix before splitting.
- Farasis: split by **`group index`**.
- SDU: keep both life phases of a cell on the same side.
- Tier T cells must not appear in any Tier F or C evaluation.

**Recommended loader contract.** Every dataset adapter returns a common schema
(`time_s, current_A, voltage_V, temperature_C, capacity_Ah, cycle_index, cell_id, dataset_id,
trust_tier`) plus a per-dataset capability flag set (`has_temperature`, `has_measured_ir`,
`has_eis`). M1 checks capabilities before running its thermal sub-model; M4 checks
`trust_tier` before allowing corruption. **Encoding the quarantine in the type system is what
prevents an accidental circular result** six months from now.

---

## 5. Corpus-level gaps

Carried from [ARCHITECTURE.md](ARCHITECTURE.md) §6, stated here in data terms:

1. **No real attack data.** Every corruption is simulated by our own harness.
2. **All data is cell-level.** No pack telemetry, no CAN bus, no BMS network traffic, no
   cell-to-cell imbalance. M5's pack-level localisation is architectural, not validated.
3. **No labelled real faults** — no thermal runaway, no internal short. M4's "genuine fault"
   class is proxied by aging (SDU second-life, RWTH EOL, and now SNL LFP and UL-Purdue, whose
   stressors are at least labelled and deliberately varied). This remains the corpus's weakest
   point. Battery Archive did **not** improve the multimodal half of it: its Michigan
   Expansion republication drops the thickness channel, so every dataset here is still
   electrical-only. Sourcing the Michigan expansion data from Deep Blue Data, or any
   internal-short dataset, is still the highest-value acquisition.
4. **No dataset carries both EIS and dynamic drive-cycle load.** M1's impedance parameters are
   therefore calibrated on one population (Tongji/NASA/RWTH) and applied to another
   (CALCE/NASA #11/XJTU). That cross-population transfer is an assumption, and should be
   reported as one.
5. **No second-life data under dynamic load.** SDU's second-life phase is lab cycling, so
   "aged cell under realistic EV load" — arguably the most operationally relevant case — is
   unrepresented.

---

## 6. Reference documents

`Ref Docs/` — `Research Proposal 503, 518.docx`, `BMS_Review_Paper_Detailed_Explainer.pdf`,
`Review Paper 1.pdf`.

Dataset-specific docs stay with their data: `Farasis/readme.txt`, `Oxford/Readme.txt`,
`ISU-ILCC/README_V2.0.pdf`, `XJTU/Data Introduction-English.pdf`,
`Tongji/Impedance raw data and fitting data/Short discription.txt`, NASA `README*.txt`.

---

## 7. Corpus inventory, provenance, and rebuilding from scratch

This section exists so the corpus can be deleted locally and reconstructed later without
losing anything. Every number was read off the files, not from source papers.

### 7.1 Verified inventory

| Dataset | Tier | Cells | Files | Adapter | Channels | On disk |
|---|:--:|--:|--:|---|---|--:|
| CALB | T | 28 | 28 | `generic` | temp, IR | 91 MB |
| CALCE_OCV | T | 6 | 6 | `generic` | — | *(in 14 MB)* |
| CALCE_DYNAMIC | F | 2 | 12 | `generic` | dynamic | *(in 14 MB)* |
| NASA_AGING | T | 34 | 34 | `nasa_aging` | temp, EIS | *(in 976 MB)* |
| NASA_RANDOM | F | 28 | 28 | `generic` | temp, dynamic | *(in 976 MB)* |
| Oxford | T | **8** | 2 076 | `oxford` | temp | 251 MB |
| RWTH | C | 48 | 1 642 | `rwth` | temp, EIS | *(in 4.8 GB)* |
| RWTH_EIS | T | 48 | 574 | `rwth_eis` | EIS | *(in 4.8 GB)* |
| SDU | C | 172 | 172 | `generic` | temp, IR | 4.3 GB |
| Stanford | V | 140 | 140 | `generic` | temp, IR | 6.7 GB |
| HUST | V | 77 | 77 | `generic` | — | 900 MB |
| Tongji | V | 77 | 130 | `generic` | EIS | 1.3 GB |
| XJTU | V | 55 | 55 | `generic` | temp | 1.3 GB |
| ISU_ILCC | V | 251 | 502 | `isu` | — | 12 GB |
| Farasis | V | 30 | 30 | `generic` | temp, IR | 9.5 GB |
| NAion | X | 60 | 60 | `naion` | — | 133 MB |
| ZNion | X | 160 | 160 | `generic` | — | 1.0 GB |
| *— Battery Archive —* | | | | | | *1.3 GB* |
| SNL_LFP | C | 30 | 30 | `batteryarchive` | temp | 293 MB |
| UL_Purdue | C | 22 | 22 | `batteryarchive` | temp | 121 MB |
| SNL_NMC | V | 32 | 32 | `batteryarchive` | temp | 202 MB |
| SNL_NCA | V | 24 | 24 | `batteryarchive` | temp | 101 MB |
| MichiganFormation | V | 40 | 40 | `batteryarchive` | — | 335 MB |
| MichiganExpansion | V | 18 | 18 | `batteryarchive` | — | 87 MB |
| HNEI | V | 14 | 14 | `batteryarchive` | — | 140 MB |
| CALCE_BA | V | 7 | 7 | `batteryarchive` | — | 61 MB |
| **Total** | | **1 411** | **5 913** | 8 adapters | | **44 GB** |

Tier totals: **T** 124 cells · **F** 30 · **V** 765 · **C** 272 · **X** 220.

**Oxford's cell count is the one to watch.** 8 physical cells across 2 076 files — cell and
cycle live only in the filename (`Cell<n>_cyc<NNNN>_{C1,OCV}{ch,dc}`). The `oxford` adapter
parses both back out and groups by cell. Before that fix the loader reported 2 076 "cells",
and splitting on that id would have put the same physical cell on both sides of train/test.

### 7.2 Provenance and citation terms

**Battery Archive** (`SNL_*`, `HNEI`, `Michigan*`, `UL_Purdue`, `CALCE_BA`) — obtained by
direct request to the Battery Archive team, who supplied time-limited download links on
2026-09-01. Their stated code of conduct for use of the data:

- Publications using this data must cite the article describing the experiments that
  generated it.
- Individual research groups may impose additional terms; Battery Archive links to each
  group's website for those policies.
- **Cite `www.batteryarchive.org` as the download source.**
- They ask to be sent a reference to any work that uses the data, for their publication list.

> Their download links expired around 2026-09-15. Re-request from Battery Archive rather than
> assuming the links still work.

#### Obligations to discharge before publishing

None of these have been done. They are recorded here rather than acted on, because three of
the four only become due at publication and the fourth is a message that should go out in your
name, not automatically. Work through this list when a paper, preprint, or public release
using this corpus is being prepared.

- [ ] **Cite the originating article for each Battery Archive dataset used.** Battery Archive
      is the distributor, not the experimenter — their terms ask for the paper describing the
      experiments themselves. Seven sets are in play: `SNL_LFP`, `SNL_NCA`, `SNL_NMC`, `HNEI`,
      `MichiganFormation`, `MichiganExpansion`, `UL_Purdue`, plus `CALCE_BA`. **The specific
      papers have not been looked up yet** — each dataset's page on batteryarchive.org links
      its source publication.
- [ ] **Check each research group's own usage policy.** Battery Archive states that individual
      groups may impose additional terms beyond theirs, and links to each group's website. The
      groups here are Sandia National Laboratories, the Hawaii Natural Energy Institute, the
      University of Michigan (two separate releases), Purdue/UL, and CALCE at the University of
      Maryland. **None of these pages have been checked.**
- [ ] **Cite `www.batteryarchive.org` as the source the data was downloaded from.** This is
      separate from and additional to the per-dataset article citation above.
- [ ] **Send Battery Archive a reference to the finished work**, which they add to their
      publication list. Their contact is the address that supplied the download links
      (Battery Archive Info, 2026-09-01).

The same principle applies to the fourteen Kaggle-hosted labs: each has its own source paper,
reachable through the per-dataset documentation listed below. Distributing the corpus is not
the same as being free to publish on it uncited.

**The other fourteen labs** were consolidated separately and are re-hosted as a single Kaggle
dataset. Each retains its original per-dataset documentation alongside its data:
`Farasis/readme.txt`, `Oxford/Readme.txt`, `ISU-ILCC/README_V2.0.pdf`,
`XJTU/Data Introduction-English.pdf`,
`Tongji/Impedance raw data and fitting data/Short discription.txt`, NASA `README*.txt`.
**Those files must travel with the data** — they are the link back to each source paper, and
the same applies to the original file and folder names, which is why only ASCII normalisation
was ever applied to them.

### 7.3 Rebuilding `Datasets/` from nothing

**Step 1 — the fourteen-lab corpus.** Download the consolidated Kaggle archive (`archive.zip`,
45.4 GB uncompressed, 11 452 files, `Datasets/` at its root) and extract it into the repo root.

> **Do not use the system `unzip`.** On macOS it stops silently at ~4 GB on this zip64 archive,
> extracting 3 of 14 datasets, and still **exits 0**. Use Python's `zipfile`, which handles it
> correctly, and verify the result with `du -sh Datasets` (expect ~43 GB before Battery
> Archive is added).

```bash
python3 -c "import zipfile; zipfile.ZipFile('archive.zip').extractall('.')"
```

**Step 2 — Battery Archive.** Re-request the links, download the nine zips into one folder,
then dry-run the ingest and read its column report before converting for real:

```bash
python tools/ingest_batteryarchive.py --zips <folder of zips> --out . --dry-run
```

```bash
python tools/ingest_batteryarchive.py --zips <folder of zips> --out .
```

Oxford is skipped automatically as a duplicate; CALCE is routed to `BatteryArchive/CALCE/` so
it cannot disturb the Tier T/F split at `Datasets/CALCE/`. Expect 188 cells, 76.7 M rows,
about 80 seconds.

**Step 3 — verify.** These two commands are the acceptance test for a rebuilt corpus:

```bash
python -m pytest tests/ -q
```

```bash
python tools/check_duplicates.py --fingerprint --limit 6
```

A correct rebuild gives **135 passed, 1 skipped** (the skip is `RWTH_EIS`, which has no
voltage time series) and **0 confirmed duplicates**. The test suite is the real guard here: it
checks per-chemistry voltage plausibility, that no dataset claims a channel it does not
deliver, and that Tier T data cannot reach the attack simulator.

### 7.4 Known defects, recorded so they are not rediscovered

| Where | Defect | Handling |
|---|---|---|
| `HNEI` cell `..._0.5-1.5C_m` | timeseries file has **zero rows** | excluded via `exclude` in the registry |
| Michigan Expansion | **no expansion channel** despite the name | registered Tier V; real channel is at U-Michigan Deep Blue Data |
| HNEI, Michigan ×2, CALCE_BA | temperature columns present but **entirely empty** | `temperature=False`, measured not assumed |
| UL-Purdue `CF10DPA` pouch cell | no temperature (21 of 22 cells have it) | returns NaN; capability flag stays true for the set |
| SNL NMC | discharges to a **1.999 V cut-off** | a generic 2.0 V floor flags ~20 k legitimate points; use per-set bands |
| All Battery Archive | 64 rows of 76.7 M outside physical voltage bands | 0.00008 %, isolated sensor glitches |
| `Farasis`, `NASA_AGING`, `NASA_RANDOM` | map neither `capacity_Ah` nor `cycle_index` | cannot be fingerprinted, so duplicate checks involving them return *inconclusive*; mapping those columns is the top loader follow-up |
| RWTH `sanyo 002` EIS sweep `EIS00001` | **failed to convert** during the original pass, leaving a 0-byte `.zip` stub instead of a Parquet file | stub deleted; the missing sweep is recorded here instead. One sweep lost of 574 — cell 002 keeps `EIS00002`–`EIS00009` at the same timestamp. Re-convert that one file from the RWTH source release to recover it. |

**`Datasets/` now contains no `.zip` files and no zero-byte files.** `Rohdaten/` holds 2 216
files, all Parquet. The single `.zip` that used to sit there was the 0-byte stub above — an
empty artefact of a failed conversion, not an archive awaiting extraction — and was removed
so it would not travel to Kaggle as a broken file. `find Datasets -name '*.zip' -o -size 0`
returning nothing is a cheap integrity check on any rebuilt corpus.
