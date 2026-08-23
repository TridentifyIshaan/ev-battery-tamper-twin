"""Per-dataset facts: trust tier, capabilities, column names, unit scaling.

Every column name here was read off the actual Parquet files, not from the
source papers. Where a lab's header is Chinese or German it is kept verbatim,
because renaming files on disk would break the link back to their published
documentation. See DATASETS.md section 3.

Unit discipline matters more than it looks: current arrives in amps from most
labs and milliamps from HUST, Tongji and Zn-ion. For M2 a unit error is a
degraded model; for M1 it is wrong physics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Capabilities, TrustTier

MA_TO_A = 1e-3
MAH_TO_AH = 1e-3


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
        "voltage_V": "voltage_V",
        "current_A": "current_A",
        "temperature_C": "temperature_C",
        "capacity_Ah": "capacity_Ah",
    },
    notes="Batch-5 (RW_battery-*) is random walk and is treated as Tier F.",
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
# Tier T / F - CALCE is split by folder, see DATASETS.md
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
    adapter="generic",
    cell_glob="Datasets/Oxford/Oxford_Battery_Degradation_Dataset_1/*.parquet",
    columns={
        "time_s": "t",
        "voltage_V": "v",
        "capacity_Ah": "q",       # mAh -> Ah
        "temperature_C": "T",
    },
    scale={"capacity_Ah": MAH_TO_AH},
    notes="Filename encodes cell and cycle: Cell<n>_cyc<NNNN>_{C1,OCV}{ch,dc}.",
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


def spec(dataset_id: str) -> DatasetSpec:
    try:
        return DATASETS[dataset_id]
    except KeyError:
        raise KeyError(
            f"unknown dataset {dataset_id!r}. Known: {sorted(DATASETS)}"
        ) from None


def by_tier(tier: TrustTier) -> list[str]:
    return sorted(k for k, v in DATASETS.items() if v.tier is tier)
