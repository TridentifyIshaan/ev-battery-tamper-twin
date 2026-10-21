"""Per-dataset readers.

Most labs need only "read parquet, rename columns, scale units", which the
generic adapter covers. The rest get a small special case: NASA splits charge
and discharge across files, RWTH stores numbers as German-formatted strings,
Na-ion stores capacity as strings and time as hh:mm:ss.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import pandas as pd
import pyarrow.parquet as pq

from .registry import DatasetSpec
from .schema import CANONICAL_COLUMNS, OPTIONAL_COLUMNS
from .sources import DataSource


def _empty_canonical(n: int = 0) -> pd.DataFrame:
    nan = float("nan")
    return pd.DataFrame({c: pd.Series([nan] * n, dtype="float64")
                         for c in CANONICAL_COLUMNS})


def _read_parquet(src: DataSource, path: str, columns=None) -> pd.DataFrame:
    """Read a Parquet file, requesting only the columns it actually has.

    Some datasets (e.g. half of Stanford lacks `test_time`) do not carry every
    mapped column; asking pyarrow for a missing one raises ArrowInvalid. Missing
    channels are filled with NaN later by `_to_canonical`.
    """
    fh = src.open(path)
    if columns is not None:
        present = set(pq.ParquetFile(fh).schema_arrow.names)
        columns = [c for c in columns if c in present]
        fh.seek(0)
    table = pq.read_table(fh, columns=columns)
    return table.to_pandas()


def _to_canonical(df: pd.DataFrame, spec: DatasetSpec, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Rename to canonical columns, scale units, fill missing channels."""
    if columns is None:
        target_cols = CANONICAL_COLUMNS
        out = _empty_canonical(len(df))
    else:
        target_cols = [c for c in columns if c in CANONICAL_COLUMNS]
        nan = float("nan")
        out = pd.DataFrame({c: pd.Series([nan] * len(df), dtype="float64") for c in target_cols})

    for canon, source_col in spec.columns.items():
        if canon in target_cols and source_col in df.columns:
            out[canon] = pd.to_numeric(df[source_col], errors="coerce")
    for canon, factor in spec.scale.items():
        if canon in out.columns:
            out[canon] = out[canon] * factor

    # Forward optional channels if present
    for opt in ("soh", "capacity_Ah"):
        if opt in df.columns and opt not in out.columns:
            out[opt] = pd.to_numeric(df[opt], errors="coerce")

    return out[target_cols + [c for c in ("soh", "capacity_Ah") if c in out.columns and c not in target_cols]]


# --------------------------------------------------------------------------


def generic(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...],
            columns: Sequence[str] | None = None) -> pd.DataFrame:
    source_cols = None
    if columns is not None and spec.columns:
        source_cols = [spec.columns[c] for c in columns if c in spec.columns]
        for opt in ("soh", "capacity_Ah"):
            if opt in spec.columns:
                source_cols.append(spec.columns[opt])
        if not source_cols:
            source_cols = None
    frames = [_to_canonical(_read_parquet(src, p, columns=source_cols), spec, columns=columns) for p in paths]
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()


def nasa_aging(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    """NASA #5: discharge.parquet plus the matching charge.parquet."""
    frames = []
    for p in paths:
        for kind in ("discharge", "charge"):
            path = p.replace("discharge.parquet", f"{kind}.parquet")
            if not src.exists(path):
                continue
            df = _read_parquet(src, path)
            load_col = "Current_load" if kind == "discharge" else "Current_charge"
            out = _empty_canonical(len(df))
            out["time_s"] = pd.to_numeric(df.get("Time"), errors="coerce")
            out["voltage_V"] = pd.to_numeric(df.get("Voltage_measured"), errors="coerce")
            out["current_A"] = pd.to_numeric(
                df.get("Current_measured", df.get(load_col)), errors="coerce")
            out["temperature_C"] = pd.to_numeric(
                df.get("Temperature_measured"), errors="coerce")
            out["cycle_index"] = pd.to_numeric(df.get("cycle_idx"), errors="coerce")
            frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()


def _drop_units_row(df: pd.DataFrame) -> pd.DataFrame:
    """RWTH row 0 is a units header ('V', 'A', 'Ah', 'TBAC1'), not data."""
    if len(df) == 0:
        return df
    first = df.iloc[0]
    for v in first:
        if isinstance(v, str) and v.strip() and not _looks_numeric(v):
            return df.iloc[1:].reset_index(drop=True)
    return df


def _looks_numeric(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def rwth(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    """RWTH cycling files.

    Numbers are stored as strings but use ordinary dot decimals - no locale
    conversion needed. What does need handling is the units row at index 0.
    """
    frames = []
    for p in paths:
        df = _drop_units_row(_read_parquet(src, p))
        out = _empty_canonical(len(df))
        for canon, col in spec.columns.items():
            if col in df.columns:
                out[canon] = pd.to_numeric(df[col], errors="coerce")
        for canon, factor in spec.scale.items():
            out[canon] = out[canon] * factor
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()


def rwth_eis(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    """RWTH impedance sweeps - a different schema from the cycling files.

    Returns the canonical frame with voltage only, plus impedance columns
    appended, since EIS has no meaningful time series.
    """
    frames = []
    for p in paths:
        df = _drop_units_row(_read_parquet(src, p))
        out = _empty_canonical(len(df))
        out["time_s"] = pd.to_numeric(df.get("Programmdauer"), errors="coerce")
        out["cycle_index"] = pd.to_numeric(df.get("Zyklus"), errors="coerce")
        for src_col, dst in (("ActFreq", "freq_Hz"), ("Zreal1", "z_real_ohm"),
                             ("Zimg1", "z_imag_ohm"), ("Betrag", "z_mag_ohm"),
                             ("Phase", "z_phase_deg")):
            if src_col in df.columns:
                out[dst] = pd.to_numeric(df[src_col], errors="coerce")
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()


def _hhmmss_to_seconds(s: pd.Series) -> pd.Series:
    td = pd.to_timedelta(s.astype("string"), errors="coerce")
    return td.dt.total_seconds()


def naion(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    """Na-ion: capacity stored as strings, time as hh:mm:ss strings."""
    frames = []
    for p in paths:
        df = _read_parquet(src, p)
        out = _to_canonical(df, spec)
        if "总时间(hh:mm:ss)" in df.columns:
            out["time_s"] = _hhmmss_to_seconds(df["总时间(hh:mm:ss)"])
        for col in ("放电容量(Ah)", "充电容量(Ah)"):
            if col in df.columns:
                vals = pd.to_numeric(df[col].astype("string"), errors="coerce")
                out["capacity_Ah"] = out["capacity_Ah"].fillna(vals)
        # folder layout uses English headers instead
        if "Voltage/V" in df.columns:
            out["voltage_V"] = pd.to_numeric(df["Voltage/V"], errors="coerce")
            out["current_A"] = pd.to_numeric(df["Current/A"], errors="coerce")
            out["capacity_Ah"] = pd.to_numeric(df["Capacity/Ah"], errors="coerce")
            out["cycle_index"] = pd.to_numeric(df["Cycle"], errors="coerce")
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()


def isu(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    """ISU-ILCC keeps QV curves rather than raw V/I/T time series."""
    frames = []
    for p in paths:
        df = _read_parquet(src, p)
        out = _empty_canonical(len(df))
        if {"Q", "V"} <= set(df.columns):
            out["capacity_Ah"] = pd.to_numeric(df["Q"], errors="coerce")
            out["voltage_V"] = pd.to_numeric(df["V"], errors="coerce")
            for a, b in (("t", "time_s"), ("I", "current_A"), ("cycle_idx", "cycle_index")):
                if a in df.columns:
                    out[b] = pd.to_numeric(df[a], errors="coerce")
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()


#: Cell1_cyc0000_C1ch.parquet -> cell "Cell1", cycle 0, segment "C1ch"
_OXFORD_NAME = re.compile(r"(Cell\d+)_cyc(\d+)_(C1ch|C1dc|OCVch|OCVdc)")


def oxford(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    """Oxford, grouped by physical cell rather than by file.

    Oxford ships one file per cell per characterisation cycle per segment -
    2 076 files for 8 cells. Nothing inside a file identifies the cell or the
    cycle; both live only in the filename, so they are parsed back out here.

    This matters for splitting. Treating each file as a cell would report 2 076
    cells, and a split on that id would put the same physical cell on both
    sides of train/test - the exact leakage the framework's "split by cell, never
    by cycle" rule (see README.md Section 9 & Ref Docs/Academic_Defense_Guide.md Q4)
    exists to prevent.

    `time_s` stays as the lab recorded it: it restarts at zero in every segment,
    because each file is its own measurement run. Group on `cycle_index` and
    `segment` before treating time as continuous.
    """
    frames = []
    for p in paths:
        m = _OXFORD_NAME.search(p)
        df = _read_parquet(src, p)
        out = _to_canonical(df, spec)
        if m:
            out["cycle_index"] = float(m.group(2))
            out["segment"] = m.group(3)
        frames.append(out)
    if not frames:
        return _empty_canonical()
    combined = pd.concat(frames, ignore_index=True)
    rest = [c for c in combined.columns if c not in CANONICAL_COLUMNS]
    return combined[CANONICAL_COLUMNS + rest]


def batteryarchive(src: DataSource, spec: DatasetSpec,
                   paths: tuple[str, ...]) -> pd.DataFrame:
    """The seven Battery Archive sources - one reader for all of them.

    Battery Archive republishes every lab behind a single standardised schema
    already in A / Ah / V / degC, so the unit scaling that dominates the other
    adapters does not apply here. Two things still need handling:

    Capacity. They split charge and discharge into separate columns rather than
    signing one. `capacity_Ah` takes discharge, which is what the rest of the
    corpus means by capacity, and charge is kept alongside for coulombic
    efficiency work.

    Temperature. Where both cell and environment temperature exist, cell
    temperature is the physical one M1 needs; ambient goes to `ambient_C`.
    Falling back to ambient silently would hand M1's thermal sub-model a
    constant, which fits a plausible-looking and entirely wrong hA.
    """
    frames = []
    for p in paths:
        df = _read_parquet(src, p)
        out = _to_canonical(df, spec)

        if "Cell_Temperature (C)" in df.columns:
            out["temperature_C"] = pd.to_numeric(
                df["Cell_Temperature (C)"], errors="coerce")
        if "Environment_Temperature (C)" in df.columns:
            out["ambient_C"] = pd.to_numeric(
                df["Environment_Temperature (C)"], errors="coerce")
        if "Charge_Capacity (Ah)" in df.columns:
            out["charge_capacity_Ah"] = pd.to_numeric(
                df["Charge_Capacity (Ah)"], errors="coerce")
        if spec.capabilities.expansion:
            for col in ("Expansion (mm)", "Expansion_Range (mm)"):
                if col in df.columns:
                    out["expansion_mm"] = pd.to_numeric(df[col], errors="coerce")
                    break
        frames.append(out)
    if not frames:
        return _empty_canonical()
    combined = pd.concat(frames, ignore_index=True)
    lead = CANONICAL_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in combined.columns]
    rest = [c for c in combined.columns if c not in lead]
    return combined[lead + rest]


ADAPTERS = {
    "generic": generic,
    "nasa_aging": nasa_aging,
    "rwth": rwth,
    "rwth_eis": rwth_eis,
    "naion": naion,
    "isu": isu,
    "batteryarchive": batteryarchive,
    "oxford": oxford,
}
