"""Per-dataset readers.

Most labs need only "read parquet, rename columns, scale units", which the
generic adapter covers. The rest get a small special case: NASA splits charge
and discharge across files, RWTH stores numbers as German-formatted strings,
Na-ion stores capacity as strings and time as hh:mm:ss.
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from .registry import DatasetSpec
from .schema import CANONICAL_COLUMNS
from .sources import DataSource


def _empty_canonical(n: int = 0) -> pd.DataFrame:
    nan = float("nan")
    return pd.DataFrame({c: pd.Series([nan] * n, dtype="float64")
                         for c in CANONICAL_COLUMNS})


def _read_parquet(src: DataSource, path: str, columns=None) -> pd.DataFrame:
    table = pq.read_table(src.open(path), columns=columns)
    return table.to_pandas()


def _to_canonical(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Rename to canonical columns, scale units, fill missing channels."""
    out = _empty_canonical(len(df))
    for canon, source_col in spec.columns.items():
        if source_col in df.columns:
            out[canon] = pd.to_numeric(df[source_col], errors="coerce")
    for canon, factor in spec.scale.items():
        out[canon] = out[canon] * factor
    return out[CANONICAL_COLUMNS]


# --------------------------------------------------------------------------


def generic(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame:
    frames = [_to_canonical(_read_parquet(src, p), spec) for p in paths]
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


ADAPTERS = {
    "generic": generic,
    "nasa_aging": nasa_aging,
    "rwth": rwth,
    "rwth_eis": rwth_eis,
    "naion": naion,
    "isu": isu,
}
