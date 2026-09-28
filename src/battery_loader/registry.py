"""battery_loader/registry.py - Per-dataset specifications: trust tier, capabilities, column names, unit scaling.

Every column name here was read off the actual Parquet files, not from the
source papers. Where a lab's header is Chinese or German it is kept verbatim,
because renaming files on disk would break the link back to their published
documentation. See README.md Section 5 ("Universal Dataset Corpus & Strict Trust Tiers").

Unit discipline matters more than it looks: current arrives in amps from most
labs and milliamps from HUST, Tongji and Zn-ion. For M2 a unit error is a
degraded model; for M1 it is wrong physics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Capabilities, TrustTier

MA_TO_A = 1e-3
MAH_TO_AH = 1e-3
MIN_TO_S = 60.0


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    tier: TrustTier
    capabilities: Capabilities
    adapter: str
    #: canonical name -> source column name
    columns: dict[str, str] = field(default_factory=dict)
    #: canonical name -> multiplier applied after renaming
    scale: dict[str, float] = field(default_factory=dict)
    #: glob identifying one cell's primary time-series file
    cell_glob: str = ""
    #: substring; paths containing it are excluded from cell_glob
    exclude: str = ""
    #: regex with one group, used to derive cell_id from a path
    cell_id_re: str = ""
    notes: str = ""


DATASETS: dict[str, DatasetSpec] = {}


def _reg(spec: DatasetSpec) -> None:
    DATASETS[spec.dataset_id] = spec


# --------------------------------------------------------------------------
# Tier V - data-driven training and held-out validation
# --------------------------------------------------------------------------

_reg(DatasetSpec(
    dataset_id="HUST",
    tier=TrustTier.VALIDATION,
    capabilities=Capabilities(),  # no temperature channel
    adapter="generic",
    cell_glob="Datasets/HUST/*/data.parquet",
    columns={
        "current_A": "Current (mA)",
        "voltage_V": "Voltage (V)",
        "capacity_Ah": "Capacity (mAh)",
        "time_s": "Time (s)",
        "cycle_index": "Cycle number",
    },
    scale={"current_A": MA_TO_A, "capacity_Ah": MAH_TO_AH},
    notes="summary.parquet carries a precomputed `rul` column.",
))

_reg(DatasetSpec(
    dataset_id="Stanford",
    tier=TrustTier.VALIDATION,
    capabilities=Capabilities(temperature=True, measured_ir=True),
    adapter="generic",
    cell_glob="Datasets/Stanford/*/*/cycles_interpolated.parquet",
    columns={
        "voltage_V": "voltage",
        "current_A": "current",
        "temperature_C": "temperature",
        "capacity_Ah": "discharge_capacity",
        "cycle_index": "cycle_index",
        "time_s": "test_time",   # absent in the Severson half; filled with NaN
    },
    notes="summary.parquet is a ready-made 16-column per-cycle feature table.",
))

_reg(DatasetSpec(
    dataset_id="Tongji",
    tier=TrustTier.VALIDATION,
    capabilities=Capabilities(eis=True),  # EIS lives in a separate folder
    adapter="generic",
    cell_glob="Datasets/Tongji/Dataset_*/*.parquet",
    columns={
        "time_s": "time/s",
        "voltage_V": "Ecell/V",
        "current_A": "<I>/mA",
        "capacity_Ah": "Q discharge/mA.h",
        "cycle_index": "cycle number",
    },
    scale={"current_A": MA_TO_A, "capacity_Ah": MAH_TO_AH},
    notes="No temperature. Source papers cite cells with '#'; files drop it.",
))

_reg(DatasetSpec(
    dataset_id="XJTU",
    tier=TrustTier.VALIDATION,   # Batch-5 is overridden to FIELD below
    capabilities=Capabilities(temperature=True),
    adapter="generic",
    cell_glob="Datasets/XJTU/Batch-*/*/data.parquet",
    columns={
        "time_s": "relative_time_min",
        "voltage_V": "voltage_V",
        "current_A": "current_A",
        "temperature_C": "temperature_C",
        "capacity_Ah": "capacity_Ah",
    },
    scale={"time_s": MIN_TO_S},
    notes=(
        "Batch-5 (RW_battery-*) is random walk and is treated as Tier F. "
        "Time is recorded in minutes as relative_time_min; there is no cycle "
        "column, so cycle_index is NaN and segmentation has to come from the "
        "current sign."
    ),
))

_reg(DatasetSpec(
    dataset_id="Farasis",
    tier=TrustTier.VALIDATION,
    capabilities=Capabilities(temperature=True, measured_ir=True),
    adapter="generic",
    cell_glob="Datasets/Farasis/raw_data/*/*.parquet",
    columns={
        "current_A": "current (A)",
        "voltage_V": "voltage (V)",
        "temperature_C": "temp",
    },
    notes="Split by group index, not cell - group siblings are near-identical.",
))

# --------------------------------------------------------------------------
# Tier C - genuine degradation, the false-positive control for M4
# --------------------------------------------------------------------------

_reg(DatasetSpec(
    dataset_id="SDU",
    tier=TrustTier.CONTROL,
    capabilities=Capabilities(temperature=True, measured_ir=True),
    adapter="generic",
    cell_glob="Datasets/SDU/*_phase/*.parquet",
    columns={
        "time_s": "Test_Time(s)",
        "current_A": "Current(A)",
        "voltage_V": "Voltage(V)",
        "temperature_C": "Aux_Temperature_1(C)",
        "capacity_Ah": "Discharge_Capacity(Ah)",
        "cycle_index": "Cycle_Index",
    },
    notes="Same cell appears in both life phases; keep them on one side of a split.",
))

# --------------------------------------------------------------------------
# Tier T / F - CALCE is split by folder, see README.md Section 5
# --------------------------------------------------------------------------

_CALCE_COLUMNS = {
    "time_s": "Test_Time(s)",
    "current_A": "Current(A)",
    "voltage_V": "Voltage(V)",
    "capacity_Ah": "Discharge_Capacity(Ah)",
    "cycle_index": "Cycle_Index",
}

_reg(DatasetSpec(
    dataset_id="CALCE_OCV",
    tier=TrustTier.CALIBRATION,
    capabilities=Capabilities(),
    adapter="generic",
    cell_glob="Datasets/CALCE/*OCV*/Channel*.parquet",
    columns=_CALCE_COLUMNS,
    notes="Incremental-current OCV. Supplies M1a's OCV-SOC curve.",
))

_reg(DatasetSpec(
    dataset_id="CALCE_DYNAMIC",
    tier=TrustTier.FIELD,
    capabilities=Capabilities(dynamic_load=True),
    adapter="generic",
    cell_glob="Datasets/CALCE/SP2_25C_*/*/*.parquet",
    columns=_CALCE_COLUMNS,
    notes=(
        "DST/FUDS/US06 drive cycles - the primary FDI target. No temperature, "
        "and Internal_Resistance/AC_Impedance are all-zero placeholders."
    ),
))

_reg(DatasetSpec(
    dataset_id="Oxford",
    tier=TrustTier.CALIBRATION,
    capabilities=Capabilities(temperature=True),
    adapter="oxford",
    cell_glob="Datasets/Oxford/Oxford_Battery_Degradation_Dataset_1/*.parquet",
    cell_id_re=r"/(Cell\d+)_cyc",
    columns={
        "time_s": "t",
        "voltage_V": "v",
        "capacity_Ah": "q",       # mAh -> Ah
        "temperature_C": "T",
    },
    scale={"capacity_Ah": MAH_TO_AH},
    notes=(
        "8 physical cells in 2 076 files. Cell and cycle live only in the "
        "filename - Cell<n>_cyc<NNNN>_{C1,OCV}{ch,dc} - so the adapter parses "
        "both back out and groups by cell. time_s restarts within each segment."
    ),
))

# --------------------------------------------------------------------------
# Tier X - chemistry transfer. M1c does not transfer to these.
# --------------------------------------------------------------------------

_reg(DatasetSpec(
    dataset_id="ZNion",
    tier=TrustTier.TRANSFER,
    capabilities=Capabilities(),
    adapter="generic",
    cell_glob="Datasets/ZNion/Batch-*/*/record.parquet",
    columns={
        "cycle_index": "循环序号",
        "time_s": "测试时间",
        "voltage_V": "电压/V",
        "current_A": "电流/mA",
        "capacity_Ah": "容量/mAh",
    },
    scale={"current_A": MA_TO_A, "capacity_Ah": MAH_TO_AH},
    notes="cycle.parquet carries precomputed Coulombic efficiency 库伦效率/%.",
))

_reg(DatasetSpec(
    dataset_id="NAion",
    tier=TrustTier.TRANSFER,
    capabilities=Capabilities(),
    adapter="naion",
    cell_glob="Datasets/NAion/*.parquet",
    columns={
        "cycle_index": "循环号",
        "current_A": "电流(A)",
        "voltage_V": "电压(V)",
    },
    notes="Capacity columns are strings; times are hh:mm:ss strings.",
))

_reg(DatasetSpec(
    dataset_id="CALB",
    tier=TrustTier.CALIBRATION,
    capabilities=Capabilities(temperature=True, measured_ir=True),
    adapter="generic",
    cell_glob="Datasets/CALB/*degC/*/record.parquet",
    columns={
        "cycle_index": "循环号",
        "time_s": "时间",
        "current_A": "电流(A)",
        "voltage_V": "电压(V)",
        "capacity_Ah": "容量(Ah)",
    },
    notes=(
        "Five ambient temperatures (-10..45 degC) - the Arrhenius spread for M1c. "
        "Ships precomputed dQ/dV(mAh/V) and DCIR(mOhm)."
    ),
))

# --------------------------------------------------------------------------
# Special layouts
# --------------------------------------------------------------------------

_reg(DatasetSpec(
    dataset_id="NASA_AGING",
    tier=TrustTier.CALIBRATION,
    capabilities=Capabilities(temperature=True, eis=True),
    adapter="nasa_aging",
    cell_glob="Datasets/NASA/5. Battery Data Set/*/*/discharge.parquet",
    notes="charge/discharge/impedance split across files per battery.",
))

_reg(DatasetSpec(
    dataset_id="NASA_RANDOM",
    tier=TrustTier.FIELD,
    capabilities=Capabilities(temperature=True, dynamic_load=True),
    adapter="generic",
    cell_glob="Datasets/NASA/11. Randomized Battery Usage Data Set/*/data/Matlab/*/steps.parquet",
    columns={
        "time_s": "relativeTime",
        "voltage_V": "voltage",
        "current_A": "current",
        "temperature_C": "temperature",
        "cycle_index": "step_idx",
    },
    notes="Random-walk current. The hardest M4 case: attack vs load variance.",
))

_reg(DatasetSpec(
    dataset_id="RWTH",
    tier=TrustTier.CONTROL,
    capabilities=Capabilities(temperature=True, eis=True),
    adapter="rwth",
    cell_glob="Datasets/RWTH-2021-04545_818642/Rohdaten/*.parquet",
    exclude="EIS",
    cell_id_re=r"sanyo (\d+)",
    columns={
        "time_s": "Programmdauer",
        "voltage_V": "Spannung",
        "current_A": "Strom",
        "temperature_C": "Temp1",
        "capacity_Ah": "AhAkku",
        "cycle_index": "Zyklus",
    },
    notes=(
        "Numerics are strings with standard dot decimals, and row 0 of every "
        "file is a units header ('V', 'A', 'Ah') that must be dropped. "
        "1642 cycling files; the 574 EIS files have a different schema and "
        "are registered separately as RWTH_EIS."
    ),
))

_reg(DatasetSpec(
    dataset_id="RWTH_EIS",
    tier=TrustTier.CALIBRATION,
    capabilities=Capabilities(eis=True),
    adapter="rwth_eis",
    cell_glob="Datasets/RWTH-2021-04545_818642/Rohdaten/*EIS*.parquet",
    cell_id_re=r"sanyo (\d+)",
    notes="Impedance sweeps: StartFreq/ActFreq, Zreal1, Zimg1, Betrag, Phase.",
))

_reg(DatasetSpec(
    dataset_id="ISU_ILCC",
    tier=TrustTier.VALIDATION,
    capabilities=Capabilities(),
    adapter="isu",
    cell_glob="Datasets/ISU-ILCC/rpt/*/*/QV_discharge_C_*.parquet",
    notes="Four parallel views per cell. Filter on Valid_cells.csv first.",
))


# --------------------------------------------------------------------------
# Battery Archive - seven labs behind one standardised schema
#
# batteryarchive.org republishes each lab in identical CSV columns, already in
# A / Ah / V / degC, so these need one adapter and no unit scaling. Produced by
# tools/ingest_batteryarchive.py.
#
# Two of the nine zips are deliberately absent:
#   Oxford  duplicates Datasets/Oxford (same Degradation Dataset 1). Not ingested.
#   CALCE   is the CS2/CX2 cycling series, NOT the INR18650-20R OCV + drive-cycle
#           slice at Datasets/CALCE. Registered separately as CALCE_BA so the
#           existing T/F folder split is never disturbed.
# --------------------------------------------------------------------------

_BA_COLUMNS = {
    "time_s": "Test_Time (s)",
    "voltage_V": "Voltage (V)",
    "current_A": "Current (A)",
    "capacity_Ah": "Discharge_Capacity (Ah)",
    "cycle_index": "Cycle_Index",
}

#: every Battery Archive cell lives in its own folder: <Source>/<cell>/<kind>.parquet
_BA_CELL_ID = r"/BatteryArchive/[^/]+/([^/]+)/[^/]+\.parquet$"


def _reg_ba(dataset_id: str, folder: str, tier: TrustTier,
            capabilities: Capabilities, notes: str, exclude: str = "") -> None:
    _reg(DatasetSpec(
        dataset_id=dataset_id,
        tier=tier,
        capabilities=capabilities,
        adapter="batteryarchive",
        cell_glob=f"Datasets/BatteryArchive/{folder}/*/timeseries.parquet",
        cell_id_re=_BA_CELL_ID,
        columns=_BA_COLUMNS,
        notes=notes,
        exclude=exclude,
    ))


# Tier C - the false-positive control set for M4. Before these, Tier C was only
# SDU and RWTH, which made "genuine degradation the detector must not flag" the
# thinnest partition in the corpus. SNL varies temperature, depth of discharge
# and rate deliberately, so degradation here is real and its cause is labelled.
_reg_ba(
    "SNL_LFP", "SNL_LFP", TrustTier.CONTROL,
    Capabilities(temperature=True),
    "A123 LFP 18650 across 15/25/35 degC x 0-100/20-80/40-60 % DOD x rate. "
    "Longest-running of the three SNL sets; the primary M4 false-positive control.",
)
_reg_ba(
    "UL_Purdue", "UL_Purdue", TrustTier.CONTROL,
    Capabilities(temperature=True),
    "NCA 18650, 22 cells on an N/R x 10/15/20 x OV/NA/EX stressor grid at 23 degC. "
    "21 of 22 carry cell temperature at 2 s; the lone pouch cell (CF10DPA) does "
    "not, and comes back as NaN. The only Battery Archive set besides SNL with a "
    "real thermal channel.",
)

# Tier V - held-out evaluation. SNL NCA/NMC pair with SNL LFP to give one
# protocol family across three chemistries, a cleaner ablation than Tongji's.
_reg_ba(
    "SNL_NCA", "SNL_NCA", TrustTier.VALIDATION,
    Capabilities(temperature=True),
    "NCA 18650, same stressor matrix as SNL_LFP. Chemistry ablation partner.",
)
_reg_ba(
    "SNL_NMC", "SNL_NMC", TrustTier.VALIDATION,
    Capabilities(temperature=True),
    "NMC 18650, same stressor matrix as SNL_LFP. Chemistry ablation partner.",
)
_reg_ba(
    "HNEI", "HNEI", TrustTier.VALIDATION,
    Capabilities(),
    "NMC-LCO 18650 at 25 degC, 30 s sampling. Both temperature columns are "
    "present but entirely empty - measured, not assumed. 14 usable cells: cell "
    "'_m' ships a zero-row timeseries file and is excluded, since it would "
    "otherwise appear in a split as a cell with no data.",
    exclude="0.5-1.5C_m/",
)
_reg_ba(
    "MichiganFormation", "MichiganFormation", TrustTier.VALIDATION,
    Capabilities(),
    "40 NMC pouch cells with deliberately varied formation protocol, and the "
    "largest of these sets at 24.7 M rows. Adaptive sampling: 10 s median, 1 s "
    "at the 10th percentile, sub-second through transitions - fine enough for "
    "M2 early-life features. No temperature: both columns present and empty.",
)
_reg_ba(
    "CALCE_BA", "CALCE", TrustTier.VALIDATION,
    Capabilities(),
    "VERIFIED DISTINCT: CX2-16/CX2-25 prismatic LCO at 25 degC, 30 s sampling - "
    "not the INR18650-20R cells in CALCE_OCV / CALCE_DYNAMIC. Different cell "
    "format and chemistry. No temperature (columns present, empty).",
)

# Michigan Expansion was originally registered Tier T on the strength of its
# expansion channel - a mechanical signal an electrical-bus attacker cannot
# spoof. Inspecting the actual zip killed that: Battery Archive's republication
# is the standard 11-column schema with NO expansion column, and no temperature
# either. What remains is 18 NMC pouch cells of V/I/Q at 10 s, which is ordinary
# Tier V material. The expansion channel exists only in the University of
# Michigan source release (Deep Blue Data), not here.
_reg_ba(
    "MichiganExpansion", "MichiganExpansion", TrustTier.VALIDATION,
    Capabilities(),
    "MISNOMER: contains no expansion data. Battery Archive republishes only the "
    "standard schema, so this is 18 NMC pouch cells of V/I/Q at 10 s with both "
    "temperature columns empty. For the actual thickness channel, go to the "
    "University of Michigan source release, not Battery Archive.",
)


def spec(dataset_id: str) -> DatasetSpec:
    try:
        return DATASETS[dataset_id]
    except KeyError:
        raise KeyError(
            f"unknown dataset {dataset_id!r}. Known: {sorted(DATASETS)}"
        ) from None


def by_tier(tier: TrustTier) -> list[str]:
    return sorted(k for k, v in DATASETS.items() if v.tier is tier)
