"""Convert the XJTU raw release into the corpus's Parquet layout.

Source: F. Wang et al., Nat. Commun. 15, 4332 (2024); data and code at Zenodo,
doi:10.5281/zenodo.10963339 (CC BY 4.0), file "Battery Dataset.zip". The archive
holds one MATLAB file per cell under `Batch-1` to `Batch-6` (for example
`Batch-1/2C_battery-1.mat`). Each file has a struct array `data` with one element
per cycle whose fields are per-sample vectors such as `relative_time_min`,
`voltage_V`, `current_A`, `capacity_Ah` and `temperature_C`, and a `summary`.
Field names and units are kept as published; `src/battery_loader/registry.py`
converts minutes to seconds.

Output, one folder per cell (the layout `registry.py` globs):

    <out>/Datasets/XJTU/<Batch-n>/<cell>/data.parquet   every cycle, concatenated in cycle order

The corpus file has no cycle column (`registry.py` segments cycles from the current
sign), so none is written unless --add-cycle is given. `relative_time_min` restarts
in every cycle; the loader rebuilds a monotonic clock.

Usage:
    python tools/convert_xjtu.py --raw "<extracted Battery Dataset folder>" --out .
    python tools/convert_xjtu.py --raw <folder> --out . --dry-run --compare <corpus root>

Status: written in December 2026 to replace the one-off conversion whose script was
not kept. It is tested on synthetic files in tests/test_converters.py; running it on
the real release and comparing with the Kaggle copy (--compare) is still to be done
(see README Section 2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["relative_time_min", "voltage_V", "current_A", "capacity_Ah"]
PREFERRED_ORDER = ["system_time", "relative_time_min", "voltage_V", "current_A",
                   "capacity_Ah", "power_Wh", "temperature_C"]


def _cycles(mat_path: Path):
    from scipy.io import loadmat  # imported here so --help works without SciPy
    try:
        m = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as exc:  # MATLAB v7.3 files are HDF5
        raise RuntimeError(f"{mat_path}: MATLAB v7.3 file, read it with h5py") from exc
    if "data" not in m:
        raise ValueError(f"{mat_path}: no `data` variable (found {sorted(k for k in m if not k.startswith('__'))})")
    data = m["data"]
    return list(np.atleast_1d(data))


def convert_cell(mat_path: Path, add_cycle: bool = False) -> pd.DataFrame:
    frames = []
    for i, cyc in enumerate(_cycles(mat_path), start=1):
        fields = list(getattr(cyc, "_fieldnames", []))
        missing = [f for f in REQUIRED if f not in fields]
        if missing:
            raise ValueError(f"{mat_path.name} cycle {i}: missing fields {missing}")
        n = np.atleast_1d(getattr(cyc, "voltage_V")).size
        cols = {}
        for f in fields:
            v = np.atleast_1d(getattr(cyc, f))
            if v.size == n and v.dtype.kind in "fiub":   # per-sample numeric channels only
                cols[f] = v.astype(float)
        df = pd.DataFrame(cols)
        order = [c for c in PREFERRED_ORDER if c in df] + [c for c in df if c not in PREFERRED_ORDER]
        df = df[order]
        if add_cycle:
            df["cycle"] = i
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="folder holding Batch-1 ... Batch-6")
    ap.add_argument("--out", required=True, type=Path, help="folder that contains (or will contain) Datasets/")
    ap.add_argument("--dry-run", action="store_true", help="read and report, write nothing")
    ap.add_argument("--add-cycle", action="store_true", help="also write the source cycle number as `cycle`")
    ap.add_argument("--compare", type=Path, default=None,
                    help="an existing corpus root (for example the Kaggle copy) to compare against")
    a = ap.parse_args(argv)

    mats = sorted(p for p in a.raw.rglob("*.mat") if p.parent.name.startswith("Batch-"))
    if not mats:
        print(f"no Batch-*/*.mat files under {a.raw}", file=sys.stderr)
        return 1
    from convert_hust import compare  # same comparison rules
    problems = 0
    for mat in mats:
        df = convert_cell(mat, add_cycle=a.add_cycle)
        rel = Path(mat.parent.name) / mat.stem
        print(f"{rel}: {len(df):,} rows, columns {list(df.columns)}")
        if a.compare is not None:
            ref = a.compare / "Datasets" / "XJTU" / rel / "data.parquet"
            diffs = compare(df, ref) if ref.exists() else [f"no corpus file {ref}"]
            for d in diffs:
                print(f"  DIFF {d}")
            problems += bool(diffs)
        if a.dry_run:
            continue
        dest = a.out / "Datasets" / "XJTU" / rel
        dest.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest / "data.parquet", index=False)
    print(f"{len(mats)} cells" + (f", {problems} differ from the corpus" if a.compare else ""))
    return 0 if problems == 0 else 2


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
