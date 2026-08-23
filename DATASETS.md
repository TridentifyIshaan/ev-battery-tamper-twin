# Datasets — Role, Trust Tier, and Component Assignment

Companion to [ARCHITECTURE.md](ARCHITECTURE.md). That document defines the components; this
one assigns the data to them.

All datasets live in `Datasets/` at the repo root (~41 GB, untracked — not in git). Every
source file has already been converted from its original format (`.mat`, `.xlsx`, `.csv`,
`.txt`) to **Parquet**, preserving original directory names and column headers. Headers are
therefore still in the language of the originating lab (Chinese for CALB / Na-ion / Zn-ion,
German for RWTH).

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
   class is proxied by aging (SDU second-life, RWTH EOL). This is the corpus's weakest point
   and the strongest argument for sourcing an internal-short or multimodal anomaly dataset.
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
