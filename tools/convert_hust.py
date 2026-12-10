"""Convert the HUST raw release into the corpus's Parquet layout.

Source: Y. Yuan, G. Ma and S. Xu, Mendeley Data, V2, doi:10.17632/nsc7hnsg4s.2
(CC BY 4.0). The release holds one pickle per cell (for example `1-1.pkl`), each a
dict `{cell_id: {"data": {cycle_no: DataFrame}, "rul": {cycle_no: int}, ...}}`, whose
per-cycle frames carry the columns that `src/battery_loader/registry.py` maps:
"Cycle number", "Time (s)", "Current (mA)", "Voltage (V)", "Capacity (mAh)" (and
"Status"). Column names and units are kept as published; the registry converts
mA and mAh.

Output, one folder per cell (the layout `registry.py` globs):

    <out>/Datasets/HUST/<cell>/data.parquet     every cycle, concatenated in cycle order
    <out>/Datasets/HUST/<cell>/summary.parquet  cycle number and the published `rul`

Usage:
    python tools/convert_hust.py --raw <folder with the extracted *.pkl files> --out .
    python tools/convert_hust.py --raw <folder> --out . --dry-run

Pickles execute code when loaded. Only run this on the file downloaded from the
DOI above, never on a pickle from anywhere else.

Status: written in December 2026 to replace the one-off conversion whose script was
not kept. It is tested on synthetic pickles in tests/test_converters.py; running it
on the real release and comparing with the Kaggle copy (--compare) is still to be
done (see README Section 2).
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import pandas as pd

KEEP = ["Status", "Cycle number", "Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]
REQUIRED = ["Cycle number", "Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]


def _cell_record(obj, cell_id: str) -> dict:
    """The per-cell dict, whether or not it is wrapped in {cell_id: ...}."""
    if isinstance(obj, dict) and "data" in obj:
        return obj
    if isinstance(obj, dict) and len(obj) == 1:
        (inner,) = obj.values()
        if isinstance(inner, dict) and "data" in inner:
            return inner
    if isinstance(obj, dict) and cell_id in obj:
        return obj[cell_id]
    raise ValueError(f"{cell_id}: unexpected pickle layout, top-level keys {list(obj)[:5]}")


def convert_cell(pkl: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cell_id = pkl.stem
    with pkl.open("rb") as fh:
        rec = _cell_record(pickle.load(fh), cell_id)
    frames = []
    for cyc in sorted(rec["data"], key=lambda c: int(c)):
        df = rec["data"][cyc]
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{cell_id} cycle {cyc}: missing columns {missing}")
        df = df[[c for c in KEEP if c in df.columns]].copy()
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    rul = rec.get("rul") or {}
    summary = pd.DataFrame({
        "Cycle number": [int(c) for c in sorted(rec["data"], key=lambda c: int(c))],
    })
    summary["rul"] = summary["Cycle number"].map(lambda c: rul.get(c, rul.get(str(c))))
    return data, summary


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(new: pd.DataFrame, ref_path: Path) -> list[str]:
    """Differences between a converted frame and an existing corpus file."""
    ref = pd.read_parquet(ref_path)
    out = []
    if list(ref.columns) != list(new.columns):
        out.append(f"columns differ: corpus {list(ref.columns)} vs new {list(new.columns)}")
    if len(ref) != len(new):
        out.append(f"rows differ: corpus {len(ref)} vs new {len(new)}")
    else:
        for c in set(ref.columns) & set(new.columns):
            a, b = ref[c].to_numpy(), new[c].to_numpy()
            try:
                if not ((a == b) | (pd.isna(a) & pd.isna(b))).all():
                    out.append(f"values differ in {c}")
            except TypeError:
                out.append(f"cannot compare {c}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="folder holding the HUST *.pkl files")
    ap.add_argument("--out", required=True, type=Path, help="folder that contains (or will contain) Datasets/")
    ap.add_argument("--dry-run", action="store_true", help="read and report, write nothing")
    ap.add_argument("--compare", type=Path, default=None,
                    help="an existing corpus root (for example the Kaggle copy) to compare against")
    a = ap.parse_args(argv)

    pkls = sorted(a.raw.rglob("*.pkl"))
    if not pkls:
        print(f"no .pkl files under {a.raw}", file=sys.stderr)
        return 1
    problems = 0
    for pkl in pkls:
        data, summary = convert_cell(pkl)
        dest = a.out / "Datasets" / "HUST" / pkl.stem
        print(f"{pkl.stem}: {len(data):,} rows, {len(summary):,} cycles")
        if a.compare is not None:
            ref = a.compare / "Datasets" / "HUST" / pkl.stem / "data.parquet"
            diffs = compare(data, ref) if ref.exists() else [f"no corpus file {ref}"]
            for d in diffs:
                print(f"  DIFF {d}")
            problems += bool(diffs)
        if a.dry_run:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        data.to_parquet(dest / "data.parquet", index=False)
        summary.to_parquet(dest / "summary.parquet", index=False)
        print(f"  sha256 data.parquet {_sha(dest / 'data.parquet')}")
    print(f"{len(pkls)} cells" + (f", {problems} differ from the corpus" if a.compare else ""))
    return 0 if problems == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
