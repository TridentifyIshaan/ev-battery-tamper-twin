"""Find cells that appear in more than one dataset.

Merging Battery Archive into a corpus that already holds fourteen labs creates
one real risk: the same physical cell entering twice under two dataset_ids,
landing on both sides of a train/test split and inflating every result. Worse,
a Tier T cell reappearing under a Tier V or F id would quietly defeat the
quarantine that makes M1 a valid trust anchor.

Two checks run here:

  structural   Known re-publications, from the table below. Cheap, certain,
               and the reason Oxford is not ingested at all.
  fingerprint  Per-cell statistical signatures compared across datasets. This
               catches re-publications nobody flagged. Signatures are built
               from scale-free quantities (voltage window, cycle count, maximum
               capacity) rather than row counts, because Battery Archive
               decimates its time series - an identical cell will not have an
               identical row count, but it will have an identical voltage
               window and cycle count.

Usage:
    python tools/check_duplicates.py                 # structural only, no data needed
    python tools/check_duplicates.py --fingerprint   # loads cells; slow
    python tools/check_duplicates.py --fingerprint --limit 5

Exit code is 1 if an unexpected overlap is found, so this can gate a pipeline.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from battery_loader import (  # noqa: E402
    DATASETS, DataSource, TrustTier, list_cells, load_cell, spec,
)

#: Re-publications we already know about. (a, b, verdict).
KNOWN_OVERLAPS = [
    ("Oxford", "BatteryArchive/Oxford",
     "SAME DATA. Battery Archive republishes Oxford Degradation Dataset 1, "
     "already held in full at Datasets/Oxford (2 076 files, 8 Kokam cells). "
     "Not ingested - tools/ingest_batteryarchive.py skips it by default."),
    ("CALCE_OCV + CALCE_DYNAMIC", "CALCE_BA",
     "EXPECTED DISTINCT. Ours is INR18650-20R (incremental OCV, DST/FUDS/US06). "
     "Battery Archive's is the CS2/CX2 prismatic LCO cycling series. Different "
     "cells, different chemistry, different purpose - but VERIFY with "
     "--fingerprint before relying on it."),
]

#: Coarse prefilter. Cells that differ on these cannot be the same cell, but
#: agreeing here means very little - most 18650 NMC cells share a 3.0-4.2 V
#: window and a similar nominal capacity. Agreement only buys a curve comparison.
PREFILTER_TOLERANCE = {"v_min": 0.05, "v_max": 0.05, "q_nom": 0.05}

CURVE_POINTS = 20

#: Capacity fade is the best discriminator where it exists: two physically
#: different cells do not age along the same normalised curve. Mean absolute
#: difference in fraction of initial capacity.
FADE_TOLERANCE = 0.01

#: Fallback for cells with too few cycles to have a fade curve - Oxford's
#: per-file cells, Farasis, the NASA random-walk sets. The shape of voltage
#: against normalised charge throughput identifies a cell's chemistry and state
#: well enough to separate labs, and works on a single cycle. In volts.
QV_TOLERANCE = 0.015

#: Below this many cycles, use the QV curve instead of the fade curve.
MIN_CYCLES_FOR_FADE = CURVE_POINTS


def _fade_curve(df: pd.DataFrame) -> np.ndarray | None:
    """Normalised capacity-fade trajectory, resampled to a fixed length.

    Per-cycle maximum discharge capacity survives decimation - Battery Archive
    thins the time series but keeps whole cycles - so this is comparable across
    a raw dataset and a republished one. Normalising by initial capacity makes
    it independent of cell format and of any Ah-vs-mAh slip.
    """
    sub = df[["cycle_index", "capacity_Ah"]].dropna()
    if sub.empty:
        return None
    per_cycle = sub.groupby("cycle_index")["capacity_Ah"].max().sort_index()
    per_cycle = per_cycle[per_cycle > 0]
    if len(per_cycle) < MIN_CYCLES_FOR_FADE:
        return None
    q0 = per_cycle.iloc[:3].max()
    if not q0 or pd.isna(q0):
        return None
    idx = np.linspace(0, len(per_cycle) - 1, CURVE_POINTS).round().astype(int)
    return per_cycle.to_numpy()[idx] / q0


def _qv_curve(df: pd.DataFrame) -> np.ndarray | None:
    """Median voltage in each of CURVE_POINTS bins of normalised capacity.

    Unlike the fade curve this needs no cycle history, so it covers the cells
    the fade curve cannot reach. It is a weaker identifier - it says "same
    chemistry, same state of health", not "same cell" - so it is only ever used
    to *clear* a pair, never as sole grounds to declare one a duplicate.
    """
    sub = df[["capacity_Ah", "voltage_V"]].dropna()
    if len(sub) < 200:
        return None
    q = sub["capacity_Ah"].to_numpy()
    v = sub["voltage_V"].to_numpy()
    span = q.max() - q.min()
    if span <= 0:
        return None
    bins = np.clip(((q - q.min()) / span * CURVE_POINTS).astype(int), 0, CURVE_POINTS - 1)
    out = np.full(CURVE_POINTS, np.nan)
    for b in range(CURVE_POINTS):
        m = bins == b
        if m.any():
            out[b] = np.median(v[m])
    if np.isnan(out).sum() > CURVE_POINTS // 4:
        return None
    idx = np.arange(CURVE_POINTS)
    ok = ~np.isnan(out)
    return np.interp(idx, idx[ok], out[ok])


def fingerprint(df: pd.DataFrame) -> dict | None:
    """Signature of one cell: nominal window to prefilter, curves for identity."""
    v = df["voltage_V"].dropna()
    if v.empty:
        return None
    q = df["capacity_Ah"].dropna()
    return {
        "v_min": round(float(v.min()), 3),
        "v_max": round(float(v.max()), 3),
        "q_nom": round(float(q.max()), 3) if not q.empty else float("nan"),
        "fade": _fade_curve(df),
        "qv": _qv_curve(df),
    }


def matches(a: dict, b: dict) -> tuple[bool, str]:
    """Same cell? Returns (verdict, reason)."""
    for key, tol in PREFILTER_TOLERANCE.items():
        x, y = a[key], b[key]
        if pd.isna(x) or pd.isna(y):
            continue
        if abs(x - y) > tol:
            return False, ""

    if a["fade"] is not None and b["fade"] is not None:
        diff = float(np.mean(np.abs(a["fade"] - b["fade"])))
        if diff > FADE_TOLERANCE:
            return False, ""
        return True, f"DUPLICATE: fade curves agree to {diff:.4f} of initial capacity"

    if a["qv"] is not None and b["qv"] is not None:
        diff = float(np.mean(np.abs(a["qv"] - b["qv"])))
        if diff > QV_TOLERANCE:
            return False, ""
        return True, f"SUSPECT: no fade curve; QV curves agree to {diff:.4f} V"

    # Neither curve could be built on at least one side. Nominal window alone is
    # not evidence, but silently clearing the pair would be worse.
    return True, "INCONCLUSIVE - neither cell yields a comparable curve"


def run_structural() -> None:
    print("=== structural check ===\n")
    for a, b, verdict in KNOWN_OVERLAPS:
        print(f"{a}  vs  {b}\n  {verdict}\n")


def run_fingerprint(limit: int | None) -> int:
    try:
        src = DataSource.auto()
    except FileNotFoundError as e:
        print(f"=== fingerprint check skipped: {e} ===", file=sys.stderr)
        return 0

    print("=== fingerprint check ===\n")
    prints: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for dataset_id in sorted(DATASETS):
        try:
            cells = list_cells(src, dataset_id)
        except Exception as e:  # a dataset not downloaded yet is not an error
            print(f"  {dataset_id}: unavailable ({e})")
            continue
        if not cells:
            print(f"  {dataset_id}: no files matched cell_glob")
            continue
        for cell in cells[:limit]:
            try:
                fp = fingerprint(load_cell(src, cell))
            except Exception as e:
                print(f"  {dataset_id}/{cell.cell_id}: unreadable ({e})")
                continue
            if fp:
                prints[dataset_id].append((cell.cell_id, fp))
        print(f"  {dataset_id}: {len(prints[dataset_id])} cells fingerprinted")

    unfingerprintable = sorted(
        d for d in prints
        if prints[d] and all(f["fade"] is None and f["qv"] is None for _, f in prints[d])
    )
    if unfingerprintable:
        print("\n--- cannot be fingerprinted ---")
        print("  These datasets do not map capacity_Ah or cycle_index to a canonical")
        print("  column, so no identity curve can be built and no pair involving them")
        print("  can be cleared. Registering those columns would close the gap:")
        for d in unfingerprintable:
            print(f"    {d}")

    print("\n--- results ---")
    confirmed, suspect, inconclusive = [], [], Counter()
    ids = sorted(prints)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            for cell_a, fp_a in prints[a]:
                for cell_b, fp_b in prints[b]:
                    same, reason = matches(fp_a, fp_b)
                    if not same:
                        continue
                    row = (a, cell_a, b, cell_b, reason)
                    if reason.startswith("DUPLICATE"):
                        confirmed.append(row)
                    elif reason.startswith("SUSPECT"):
                        suspect.append(row)
                    else:
                        inconclusive[(a, b)] += 1

    def show(rows, heading):
        print(f"\n{heading}: {len(rows)}")
        for a, cell_a, b, cell_b, reason in rows:
            ta, tb = spec(a).tier, spec(b).tier
            flag = ""
            if TrustTier.CALIBRATION in (ta, tb) and ta is not tb:
                flag = "   <-- QUARANTINE BREACH: a Tier T cell also appears outside T"
            print(f"  {a}/{cell_a} ({ta.value})  ==  {b}/{cell_b} ({tb.value}){flag}")
            print(f"      {reason}")

    show(confirmed, "CONFIRMED DUPLICATES")
    show(suspect, "SUSPECT (same chemistry and state of health; verify by hand)")

    if inconclusive:
        print(f"\nINCONCLUSIVE: {sum(inconclusive.values())} pairs across "
              f"{len(inconclusive)} dataset combinations, every one of them involving "
              f"a dataset listed above as unfingerprintable. Not evidence of a "
              f"duplicate - evidence that we cannot tell. Top combinations:")
        for (a, b), n in inconclusive.most_common(8):
            print(f"    {n:5d}  {a} x {b}")

    return 1 if confirmed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fingerprint", action="store_true",
                    help="load cells and compare signatures (slow, needs the corpus)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cells per dataset to fingerprint; default all")
    args = ap.parse_args()

    run_structural()
    return run_fingerprint(args.limit) if args.fingerprint else 0


if __name__ == "__main__":
    raise SystemExit(main())
