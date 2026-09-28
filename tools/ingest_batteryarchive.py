"""Convert Battery Archive zips into the corpus's Parquet layout.

Battery Archive re-publishes 9 labs' data behind one standardised CSV
schema, which is why 7 new datasets need one adapter rather than 7.
This script is the front half of that: zip -> Parquet under
`Datasets/BatteryArchive/<Source>/<cell>/`, preserving Battery Archive's own
column names so `src/battery_loader/registry.py` stays the single place that maps names.

Two sources are handled specially, both for de-duplication reasons:

  Oxford  Battery Archive's copy is the same Oxford Degradation Dataset 1
          already held at `Datasets/Oxford/` (2 076 files, 8 Kokam cells).
          Skipped unless --include-oxford.
  CALCE   Battery Archive's CALCE is the CS2/CX2 prismatic LCO cycling series,
          which is *not* the INR18650-20R OCV + drive-cycle slice at
          `Datasets/CALCE/`. It is written to `BatteryArchive/CALCE/` and never
          merged into `Datasets/CALCE/`, whose folder names carry the T/F split.

Usage:
    python tools/ingest_batteryarchive.py --zips ~/Downloads/BA --out .
    python tools/ingest_batteryarchive.py --zips ~/Downloads/BA --out . --dry-run

The column report at the end is the point of the --dry-run mode: it lists every
header seen per source and every header this script could not place. Read it
before trusting the conversion. An unmapped column is a channel silently lost.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Battery Archive's canonical header set. Values are the name we write; keys are
# the spellings seen in the wild (their exports vary on spacing and on
# Cell_Temperature vs Aux_Temperature).
HEADER_SYNONYMS: dict[str, str] = {}


def _syn(canonical: str, *variants: str) -> None:
    HEADER_SYNONYMS[canonical.lower().replace(" ", "")] = canonical
    for v in variants:
        HEADER_SYNONYMS[v.lower().replace(" ", "")] = canonical


_syn("Data_Point")
_syn("Test_Time (s)", "Test_Time(s)", "Test_Time")
_syn("Step_Time (s)", "Step_Time(s)", "Step_Time")
_syn("Step_Index", "Step_Idx")
_syn("Cycle_Index", "Cycle_Idx", "Cycle")
_syn("Current (A)", "Current(A)", "Current")
_syn("Voltage (V)", "Voltage(V)", "Voltage")
_syn("Charge_Capacity (Ah)", "Charge_Capacity(Ah)", "Charge_Capacity")
_syn("Discharge_Capacity (Ah)", "Discharge_Capacity(Ah)", "Discharge_Capacity")
_syn("Charge_Energy (Wh)", "Charge_Energy(Wh)", "Charge_Energy")
_syn("Discharge_Energy (Wh)", "Discharge_Energy(Wh)", "Discharge_Energy")
_syn("Cell_Temperature (C)", "Cell_Temperature(C)", "Cell_Temperature",
     "Aux_Temperature_1 (C)", "Aux_Temperature_1(C)", "Temperature (C)")
_syn("Environment_Temperature (C)", "Environment_Temperature(C)",
     "Environment_Temperature")
_syn("Date_Time", "DateTime")
# Wall-clock bounds on the cycle files. Not measurement channels - mapped only
# so they stop showing up as unmapped and drowning out a real one.
_syn("Start_Time")
_syn("End_Time")
_syn("Coulombic_Efficiency", "Coulombic_Efficiency (-)")
_syn("Energy_Efficiency", "Energy_Efficiency (-)")
_syn("Min_Current (A)", "Min_Current(A)")
_syn("Max_Current (A)", "Max_Current(A)")
_syn("Min_Voltage (V)", "Min_Voltage(V)")
_syn("Max_Voltage (V)", "Max_Voltage(V)")
_syn("Charge_Time (s)", "Charge_Time(s)")
_syn("Discharge_Time (s)", "Discharge_Time(s)")
# Michigan Expansion's distinguishing channel - the reason that set is worth
# more than its size suggests. No other dataset in the corpus is non-electrical.
_syn("Expansion (mm)", "Expansion(mm)", "Expansion", "Displacement (mm)",
     "Displacement(mm)", "Thickness (mm)", "Expansion_Range (mm)")
_syn("Expansion_Temperature (C)", "Expansion_Temperature(C)")

#: zip stem (lowercased, non-alnum stripped) -> corpus folder name
SOURCES = {
    "calce": "CALCE",
    "hnei": "HNEI",
    "michiganexpansion": "MichiganExpansion",
    "michiganformation": "MichiganFormation",
    "oxford": "Oxford",
    "snllfp": "SNL_LFP",
    "snlnca": "SNL_NCA",
    "snlnmc": "SNL_NMC",
    "ulpurdue": "UL_Purdue",
}

#: skipped by default; see module docstring
DUPLICATE_OF_EXISTING = {"Oxford": "Datasets/Oxford (Degradation Dataset 1, 8 Kokam cells)"}

CHUNK_ROWS = 250_000


def source_for(zip_path: Path) -> str | None:
    key = re.sub(r"[^a-z0-9]", "", zip_path.stem.lower())
    return SOURCES.get(key)


def normalise_headers(cols) -> tuple[dict[str, str], list[str]]:
    """Map raw CSV headers onto Battery Archive canonical names.

    Returns (rename_map, unmapped). Unmapped columns are kept as-is rather than
    dropped - losing a channel silently is the failure this whole script exists
    to avoid - but they are reported so they can be registered deliberately.
    """
    rename, unmapped = {}, []
    for c in cols:
        key = str(c).strip().lower().replace(" ", "")
        target = HEADER_SYNONYMS.get(key)
        if target is None:
            unmapped.append(str(c))
        elif target != c:
            rename[c] = target
    return rename, unmapped


def parse_cell_name(stem: str) -> tuple[str, str, dict]:
    """Split a Battery Archive filename into (cell_id, kind, metadata).

    Their convention encodes the stressor matrix in the name, e.g.
    `SNL_18650_LFP_25C_0-100_0.5-1C_a_timeseries` -> 25 degC, 0-100 % DOD,
    0.5C charge / 1C discharge, cell 'a'. For SNL that matrix *is* the
    experiment, so it is parsed rather than left in the filename.
    """
    kind = "timeseries"
    # Longest first: Michigan Expansion, Michigan Formation and one UL-Purdue
    # cell use "_timeseries_data", the rest use "_timeseries". Matching the
    # short suffix first would leave "_data" on the stem, splitting a cell's
    # timeseries and cycle files into two different cell_ids.
    for suffix in ("_timeseries_data", "_cycle_data", "_timeseries", "_cycle",
                   "_summary"):
        if stem.endswith(suffix):
            kind = "cycle" if ("cycle" in suffix or "summary" in suffix) else "timeseries"
            stem = stem[: -len(suffix)]
            break

    meta: dict[str, str] = {}
    if m := re.search(r"_(-?\d+)C_", stem + "_"):
        meta["ambient_C"] = m.group(1)
    if m := re.search(r"_(\d+-\d+)_", stem + "_"):
        meta["dod_pct"] = m.group(1)
    if m := re.search(r"_([\d.]+(?:-[\d.]+)?C)_", stem + "_"):
        meta["rate"] = m.group(1)
    for chem in ("LFP", "NCA", "NMC", "LCO", "NMC_LCO"):
        if f"_{chem}_" in stem + "_":
            meta["chemistry"] = chem
    return stem, kind, meta


def convert_csv(csv_path: Path, out_path: Path, dry_run: bool) -> tuple[int, list[str], list[str]]:
    """Stream one CSV to Parquet. Returns (rows, headers_seen, unmapped)."""
    reader = pd.read_csv(csv_path, chunksize=CHUNK_ROWS, low_memory=False)
    writer = None
    rows = 0
    headers: list[str] = []
    unmapped: list[str] = []
    try:
        for chunk in reader:
            if not headers:
                headers = [str(c) for c in chunk.columns]
                rename, unmapped = normalise_headers(chunk.columns)
            chunk = chunk.rename(columns=rename)
            rows += len(chunk)
            if dry_run:
                break
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    return rows, headers, unmapped


def ingest_zip(zip_path: Path, out_root: Path, dry_run: bool, report: dict) -> None:
    source = source_for(zip_path)
    if source is None:
        print(f"  ! unrecognised zip name {zip_path.name!r} - skipped", file=sys.stderr)
        return

    dest_root = out_root / "Datasets" / "BatteryArchive" / source
    tmp = Path(tempfile.mkdtemp(prefix=f"ba_{source}_"))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        csvs = sorted(p for p in tmp.rglob("*.csv"))
        if not csvs:
            print(f"  ! {source}: no CSVs inside {zip_path.name}", file=sys.stderr)
            return

        for csv in csvs:
            cell_id, kind, meta = parse_cell_name(csv.stem)
            out = dest_root / cell_id / f"{kind}.parquet"
            rows, headers, unmapped = convert_csv(csv, out, dry_run)
            r = report[source]
            r["cells"].add(cell_id)
            r["rows"] += rows
            r["headers"].update(headers)
            r["unmapped"].update(unmapped)
            r["meta"].update(meta.items())
            r["files"] += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", required=True, type=Path,
                    help="folder holding the downloaded Battery Archive .zip files")
    ap.add_argument("--out", default=Path("."), type=Path,
                    help="repo root; data is written under <out>/Datasets/BatteryArchive/")
    ap.add_argument("--dry-run", action="store_true",
                    help="report headers and row counts without writing Parquet")
    ap.add_argument("--include-oxford", action="store_true",
                    help="convert Oxford too, despite it duplicating Datasets/Oxford")
    args = ap.parse_args()

    zips = sorted(args.zips.glob("*.zip"))
    if not zips:
        print(f"no .zip files in {args.zips}", file=sys.stderr)
        return 1

    report: dict = defaultdict(lambda: {"cells": set(), "rows": 0, "files": 0,
                                        "headers": set(), "unmapped": set(),
                                        "meta": set()})
    for z in zips:
        source = source_for(z)
        if source in DUPLICATE_OF_EXISTING and not args.include_oxford:
            print(f"- {z.name}: SKIPPED, duplicates {DUPLICATE_OF_EXISTING[source]}")
            continue
        print(f"- {z.name} -> Datasets/BatteryArchive/{source}/"
              f"{' (dry run)' if args.dry_run else ''}")
        ingest_zip(z, args.out, args.dry_run, report)

    print("\n=== column report ===")
    for source in sorted(report):
        r = report[source]
        print(f"\n{source}: {len(r['cells'])} cells, {r['files']} files, "
              f"{r['rows']:,} rows{' (first chunk only)' if args.dry_run else ''}")
        print(f"  headers: {', '.join(sorted(r['headers']))}")
        if r["unmapped"]:
            print(f"  UNMAPPED (kept verbatim, register deliberately): "
                  f"{', '.join(sorted(r['unmapped']))}")
        if r["meta"]:
            print(f"  parsed metadata keys: {', '.join(sorted({k for k, _ in r['meta']}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
