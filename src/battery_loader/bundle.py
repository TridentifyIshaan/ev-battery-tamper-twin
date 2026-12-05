"""Real-data bundle: a compact, downloadable extract of the Kaggle corpus.

The 46.83 GB corpus only lives on Kaggle. `export_bundle` (run once there, from
Notebook 12) reads every selected cell and writes the files that the real-data
pipeline (Notebooks 13-16) reads locally:

* ``cycles.parquet`` - one row per cycle: cell, dataset, chemistry, tier, split,
  cycle number, discharge capacity, completeness flag, mean temperature, mean
  charge/discharge current, duration.
* ``curves.npz`` - for every row of ``cycles.parquet``: charge and discharge
  capacity-vs-voltage curves Q(V) on a fixed per-chemistry voltage grid (NaN
  outside the voltage range the cycle covered). This is M2's aligned input.
* ``streams.parquet`` - full-resolution samples (time, V, I, T) of selected
  complete cycles per cell: the first few (to identify each cell's own physics
  model) and some spread across its life (for detection and repair). With
  ``n_runs`` > 0 the selection is instead ``n_runs`` blocks of ``run_len``
  consecutive complete cycles spread across the cell's life, and a ``run``
  column numbers the blocks (for persistent-attack and refit experiments).
* ``manifest.json`` - the cell split (identical to Notebook 05's), settings and a
  per-cell audit (rows, cycles, sampling, current range, reason for any skip).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .loader import CellRef, DataSource, load_cell
from .sequence_dataset import segment_cycles

#: Voltage grids for the aligned Q(V) curves.
V_GRID = {
    "LFP": np.linspace(2.0, 3.65, 64),
    "NMC": np.linspace(2.5, 4.25, 64),
}
#: Cell chemistry per dataset (Stanford/HUST: A123 LFP; XJTU: NCM; Farasis: NMC pouch;
#: Tier C: SNL_LFP, UL_Purdue LFP; RWTH NMC; SDU chemistry not stated in the source, cycled
#: 3.0 to 4.2 V, so it takes the 4.2 V-class NMC grid; SDU trains no SoH model and detection
#: does not read the chemistry).
DATASET_CHEMISTRY = {
    "Stanford": "LFP", "HUST": "LFP", "XJTU": "NMC", "Farasis": "NMC",
    "SDU": "NMC", "SNL_LFP": "LFP", "UL_Purdue": "LFP", "RWTH": "NMC",
    # Tier F attack substrate: CALCE INR18650-20R (NMC); NASA random walk 18650 (LCO, 3.2 to 4.2 V,
    # inside the NMC grid)
    "CALCE_DYNAMIC": "NMC", "NASA_RANDOM": "NMC",
}


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(np.float64)


def reconstruct_time(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    """Seconds since start. Uses ``time_s``; where it is missing (Stanford's
    interpolated half) rebuilds it from charge throughput: dt = |dQ| * 3600 / |I|."""
    n = len(df)
    t = _col(df, "time_s")
    if n and np.isfinite(t).mean() > 0.9:
        t = np.nan_to_num(t, nan=float(np.nanmedian(t)))
        dt = np.diff(t, prepend=t[0])
        if (dt < 0).any():
            # Per-step relative clocks (e.g. XJTU) restart at every step: stitch them
            # into one monotonic clock, bridging each reset by the typical sample interval.
            good = dt > 0
            med = float(np.median(dt[good])) if good.any() else 1.0
            dt = np.where(dt < 0, med, dt)
            dt[0] = 0.0
            return t[0] + np.cumsum(dt), "recorded_stitched"
        return t, "recorded"
    cap, cur = _col(df, "capacity_Ah"), _col(df, "current_A")
    if n and np.isfinite(cap).mean() > 0.5 and np.isfinite(cur).mean() > 0.5:
        dq = np.abs(np.diff(cap, prepend=cap[0]))
        dt = np.where((np.abs(cur) > 0.05) & np.isfinite(dq), dq * 3600.0 / np.maximum(np.abs(cur), 1e-6), np.nan)
        good = (dt > 0) & (dt < 3600)
        med = float(np.nanmedian(dt[good])) if good.any() else 1.0
        dt = np.where(np.isfinite(dt) & good, dt, med)
        return np.cumsum(dt), "rebuilt_from_capacity"
    return np.arange(n, dtype=np.float64), "sample_index"


def qv_curve(v: np.ndarray, q: np.ndarray, grid: np.ndarray, rising: bool) -> np.ndarray:
    """Charge moved (Ah) since the segment's start voltage, at each grid voltage.

    Independent of row order (Stanford stores discharge points sorted by voltage, not
    time): points are ordered by voltage - ascending for charge, descending for
    discharge - and charge moved is taken as monotone in that direction. NaN outside
    the voltage range the segment covered.
    """
    ok = np.isfinite(v) & np.isfinite(q)
    v, q = v[ok], q[ok]
    out = np.full(len(grid), np.nan, dtype=np.float32)
    if len(v) < 5 or np.ptp(q) <= 0:
        return out
    key = v if rising else -v
    order = np.argsort(key, kind="stable")
    key, q = key[order], q[order]
    q = np.abs(q - q[0])                               # charge moved from the start voltage
    q = np.maximum.accumulate(q)
    uniq, idx = np.unique(key, return_index=True)
    if len(uniq) < 3:
        return out
    target = grid if rising else -grid
    inside = (target >= uniq[0]) & (target <= uniq[-1])
    out[inside] = np.interp(target[inside], uniq, q[idx]).astype(np.float32)
    return out


@dataclass
class CellExtract:
    cell: str
    cycles: pd.DataFrame
    curves_chg: np.ndarray
    curves_dis: np.ndarray
    streams: pd.DataFrame
    audit: Dict


def pick_runs(complete: np.ndarray, n_runs: int, run_len: int) -> List[List[int]]:
    """``n_runs`` non-overlapping blocks of ``run_len`` consecutive complete cycles,
    spread evenly over the cell's life. Blocks of strictly consecutive cycle numbers
    are preferred; if a cell has none, consecutive complete cycles are used."""
    c = np.asarray(complete, dtype=int)
    if len(c) == 0:
        return []
    if len(c) < run_len:
        return [c.tolist()]
    starts = [s for s in range(len(c) - run_len + 1) if c[s + run_len - 1] - c[s] == run_len - 1]
    if not starts:
        starts = list(range(len(c) - run_len + 1))
    chosen: List[int] = []
    for target in np.linspace(0, len(c) - run_len, n_runs):
        free = [s for s in starts if all(abs(s - o) >= run_len for o in chosen)]
        if not free:
            break
        chosen.append(min(free, key=lambda s: abs(s - target)))
    return [c[s:s + run_len].tolist() for s in sorted(chosen)]


def _empty(name: str, audit: Dict) -> CellExtract:
    z = np.empty((0, 64), dtype=np.float32)
    return CellExtract(name, pd.DataFrame(), z, z, pd.DataFrame(), audit)


def extract_frame(df: pd.DataFrame, name: str, dataset: str, split: str, tier: str = "",
                  n_first: int = 5, n_spread: int = 25, max_rows_per_cycle: int = 1500,
                  min_charge_frac: Optional[float] = 0.3, n_runs: int = 0, run_len: int = 10) -> CellExtract:
    """Per-cycle table, aligned Q(V) curves and selected full-resolution cycles for one cell frame."""
    chem = DATASET_CHEMISTRY.get(dataset, "NMC")
    t, t_source = reconstruct_time(df)
    v, i, temp, cap = _col(df, "voltage_V"), _col(df, "current_A"), _col(df, "temperature_C"), _col(df, "capacity_Ah")
    audit = {
        "cell": name, "dataset": dataset, "split": split, "rows": int(len(df)), "time_source": t_source,
        "current_p01": float(np.nanpercentile(i, 1)) if np.isfinite(i).any() else None,
        "current_p99": float(np.nanpercentile(i, 99)) if np.isfinite(i).any() else None,
        "voltage_min": float(np.nanmin(v)) if np.isfinite(v).any() else None,
        "voltage_max": float(np.nanmax(v)) if np.isfinite(v).any() else None,
        "has_temperature": bool(np.isfinite(temp).any() and np.nanstd(temp) > 0),
        "median_dt_s": float(np.nanmedian(np.diff(t))) if len(t) > 1 else None,
    }
    seg, reason = segment_cycles(df, min_charge_frac=min_charge_frac)
    if seg is None:
        audit["skipped"] = reason
        return _empty(name, audit)

    grid = V_GRID[chem]
    use_cap = seg.capacity_source == "capacity_column"
    dt = np.diff(t, prepend=t[0])
    dt = np.where((dt > 0) & (dt < 3600), dt, 0.0)
    throughput = np.cumsum(np.abs(np.nan_to_num(i)) * dt) / 3600.0
    q_src = cap if use_cap else throughput

    order = np.argsort(seg.cycle_id, kind="stable")
    rows_by_cycle = np.split(order, np.flatnonzero(np.diff(seg.cycle_id[order])) + 1)
    recs, chg_curves, dis_curves, by_k = [], [], [], {}
    for rows in rows_by_cycle:
        rows = np.sort(rows)
        k = int(seg.cycle_id[rows[0]])
        by_k[k] = rows
        dis_r, chg_r = rows[seg.discharge[rows]], rows[seg.charge[rows]]
        chg_curves.append(qv_curve(v[chg_r], q_src[chg_r], grid, rising=True))
        dis_curves.append(qv_curve(v[dis_r], q_src[dis_r], grid, rising=False))
        recs.append({
            "cell": name, "dataset": dataset, "chemistry": chem, "tier": tier, "split": split,
            "cycle": k, "capacity": float(seg.capacity[k]), "complete": bool(seg.valid[k]),
            "t_start_s": float(t[rows[0]]), "duration_s": float(t[rows[-1]] - t[rows[0]]),
            "temp_mean_C": float(np.nanmean(temp[rows])) if np.isfinite(temp[rows]).any() else np.nan,
            "i_chg_mean_A": float(np.nanmean(np.abs(i[chg_r]))) if len(chg_r) else np.nan,
            "i_dis_mean_A": float(np.nanmean(np.abs(i[dis_r]))) if len(dis_r) else np.nan,
            "n_rows": int(len(rows)),
        })
    cycles = pd.DataFrame(recs)

    complete = np.flatnonzero(seg.valid)
    run_of: Dict[int, int] = {}
    if n_runs > 0:
        runs = pick_runs(complete, n_runs, run_len)
        pick = [k for r in runs for k in r]
        run_of = {int(k): j for j, r in enumerate(runs) for k in r}
        audit.update(runs=len(runs), run_len=run_len,
                     runs_strictly_consecutive=all(r[-1] - r[0] == len(r) - 1 for r in runs))
    else:
        pick = list(complete[:n_first])
        rest = complete[n_first:]
        if len(rest):
            spread = np.unique(np.linspace(0, len(rest) - 1, min(n_spread, len(rest))).round().astype(int))
            pick += list(rest[spread])
    parts = []
    for k in pick:
        rows = by_k[int(k)]
        if len(rows) > max_rows_per_cycle:
            rows = rows[np.unique(np.linspace(0, len(rows) - 1, max_rows_per_cycle).round().astype(int))]
        parts.append(pd.DataFrame({
            "cell": name, "cycle": np.int32(k), "time_s": t[rows],
            "voltage_V": v[rows].astype(np.float32), "current_A": i[rows].astype(np.float32),
            "temperature_C": temp[rows].astype(np.float32),
            **({"run": np.int16(run_of[int(k)])} if n_runs > 0 else {}),
        }))
    streams = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    audit.update(cycles=int(len(cycles)), complete_cycles=int(seg.valid.sum()),
                 capacity_source=seg.capacity_source, discharge_sign=float(seg.discharge_sign),
                 stream_cycles=len(pick))
    return CellExtract(name, cycles, np.stack(chg_curves), np.stack(dis_curves), streams, audit)


def extract_cell(src: DataSource, cell: CellRef, split: str, **kw) -> CellExtract:
    df = load_cell(src, cell, columns=["time_s", "voltage_V", "current_A", "temperature_C",
                                       "capacity_Ah", "cycle_index"])
    tier = str(cell.meta.get("trust_tier", "")).split(".")[-1]
    try:
        return extract_frame(df, str(cell), cell.dataset_id, split, tier, **kw)
    finally:
        del df


def write_bundle(results: Sequence[CellExtract], splits: Dict[str, List[str]], out_dir: str | Path,
                 extra: Optional[Dict] = None) -> Dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = [r for r in results if len(r.cycles)]
    cycles = pd.concat([r.cycles for r in ok], ignore_index=True)
    np.savez_compressed(out / "curves.npz",
                        chg=np.concatenate([r.curves_chg for r in ok]), dis=np.concatenate([r.curves_dis for r in ok]),
                        v_grid_lfp=V_GRID["LFP"], v_grid_nmc=V_GRID["NMC"])
    cycles.to_parquet(out / "cycles.parquet", index=False)
    streams = pd.concat([r.streams for r in ok if len(r.streams)], ignore_index=True)
    streams.to_parquet(out / "streams.parquet", index=False)
    manifest = {"version": 2, "splits": splits, "chemistry": DATASET_CHEMISTRY,
                "audit": [r.audit for r in results], **(extra or {})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    return manifest


def export_bundle(src: DataSource, cells_by_split: Dict[str, Sequence[CellRef]], out_dir: str | Path,
                  n_workers: int = 4, verbose: bool = True, **extract_kw) -> Dict:
    """Extract every cell (threads, one log line per cell) and write the bundle."""
    jobs = [(split, c) for split, cs in cells_by_split.items() for c in cs]
    results: List[Optional[CellExtract]] = [None] * len(jobs)
    t0 = time.time()

    def _one(j):
        split, c = jobs[j]
        try:
            return j, extract_cell(src, c, split, **extract_kw)
        except Exception as exc:  # report and keep going
            first = str(exc).splitlines()[0][:150] if str(exc) else ""
            return j, _empty(str(c), {"cell": str(c), "dataset": c.dataset_id, "split": split,
                                      "skipped": f"{type(exc).__name__}: {first}"})

    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        futures = [pool.submit(_one, j) for j in range(len(jobs))]
        for done, fut in enumerate(as_completed(futures), start=1):
            j, res = fut.result()
            results[j] = res
            if verbose:
                el = time.time() - t0
                a = res.audit
                tail = f"SKIPPED: {a['skipped']}" if "skipped" in a else \
                    f"{a.get('complete_cycles')}/{a.get('cycles')} complete cycles, time {a.get('time_source')}"
                print(f"[{done}/{len(jobs)}] {a['split']:<7s} {res.cell}: {tail} | "
                      f"{el / 60:.1f} min, ETA {el / done * (len(jobs) - done) / 60:.1f} min", flush=True)

    manifest = write_bundle([r for r in results if r is not None],
                            {s: [str(c) for c in cs] for s, cs in cells_by_split.items()}, out_dir,
                            {"extract": dict(extract_kw), "minutes": round((time.time() - t0) / 60, 1)})
    if verbose:
        n_ok = sum(1 for a in manifest["audit"] if "skipped" not in a)
        print(f"✓ Bundle written to {out_dir}: {n_ok} cells, {len(manifest['audit']) - n_ok} skipped, "
              f"{manifest['minutes']} min", flush=True)
    return manifest


# ----------------------------------------------------------------------------- local side

@dataclass
class Bundle:
    cycles: pd.DataFrame
    chg: np.ndarray
    dis: np.ndarray
    streams: pd.DataFrame
    manifest: Dict


def load_bundle(path: str | Path) -> Bundle:
    p = Path(path)
    curves = np.load(p / "curves.npz")
    return Bundle(pd.read_parquet(p / "cycles.parquet"), curves["chg"], curves["dis"],
                  pd.read_parquet(p / "streams.parquet"), json.loads((p / "manifest.json").read_text()))


__all__ = ["V_GRID", "DATASET_CHEMISTRY", "pick_runs", "reconstruct_time", "qv_curve", "CellExtract", "extract_frame",
           "extract_cell", "write_bundle", "export_bundle", "Bundle", "load_bundle"]
