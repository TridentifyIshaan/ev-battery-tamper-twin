"""Cell-level bootstrap 95% intervals for the primary detection table (mean AUC by onset) and the clean
false-alarm rates of the negative control, from the saved scores of Notebooks 46 and 47.

Rebuilds the fused detectors exactly as the notebooks do (asserting the saved union false-alarm rates and
the saved point estimates), then resamples test cells with replacement (2000 resamples, seed 0): a resampled
cell brings all its clean and attacked cycles. Writes outputs/m3_primary/bootstrap_ci.csv.

    python3 tools/bootstrap_detection_ci.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.detect import threshold_at_fpr  # noqa: E402
from battery_loader.fused import calibrate  # noqa: E402

OUT = ROOT / "outputs"
N_BOOT, SEED = 2000, 0
DETS = ["fused", "twin", "soc_check", "repeat", "ekf_default", "ekf_best_soc"]


def auc(clean_sorted: np.ndarray, att: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted half (same as detect.roc_auc); clean_sorted is sorted, finite."""
    if len(clean_sorted) == 0 or len(att) == 0:
        return np.nan
    lo = np.searchsorted(clean_sorted, att, "left")
    hi = np.searchsorted(clean_sorted, att, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(att) * len(clean_sorted)))


def primary_scores():
    cfg = json.loads((OUT / "m3_fused/fused_config.json").read_text())
    rep, budget = cfg["repeat_score"], cfg["budget"]
    val = pd.read_parquet(OUT / "m3_fused/fused_val_scores.parquet")
    det = {ds: calibrate(g[g["mode"] == "clean"].assign(repeat=lambda d, k=ds: d[rep[k]]), ("twin", "soc_check", "repeat"), budget)  # noqa: E501
           for ds, g in val.groupby("dataset")}
    det["pooled"] = calibrate(val[val["mode"] == "clean"].assign(repeat=lambda d: d[rep["pooled"]]), ("twin", "soc_check", "repeat"), budget)  # noqa: E501
    for k, d in det.items():
        assert abs(d.union_fpr - cfg["detectors"][k]["union_fpr"]) < 1e-9, k
    thr = {tuple(k.split("/")): v for k, v in json.loads((OUT / "m3_primary/primary_config.json").read_text())["thresholds"].items()}  # noqa: E501
    out = []
    for name in ("test", "field", "tier_c"):
        df = pd.read_parquet(OUT / f"m3_primary/primary_{name}_scores.parquet")
        for grp, g in df.groupby("group"):
            k = grp if grp in ("HUST", "XJTU") else "pooled"
            g = g.assign(repeat=g[rep[k]])
            g = g.assign(fused=det[k].score(g), alarm_fused=det[k].alarm(g))
            for c in DETS[1:]:
                g[f"alarm_{c}"] = g[c] > thr[(k, c)]
            out.append(g)
    return pd.concat(out)


def drive_scores():
    cfg = json.loads((OUT / "m3_fused/fused_config.json").read_text())
    val = pd.read_parquet(OUT / "m3_drive/drive_val_scores.parquet")
    test = pd.read_parquet(OUT / "m3_drive/drive_test_scores.parquet")
    b = load_bundle(OUT / "real_bundle_drive")
    med = b.cycles[b.cycles.complete].groupby("cell").duration_s.median()
    dur = b.cycles.set_index(["cell", "cycle"]).duration_s
    for df in (val, test):
        df["long_hold"] = dur.loc[list(zip(df.cell, df.cycle))].to_numpy() > 2 * med.loc[df.cell].to_numpy()
    cl = val[(val["mode"] == "clean") & ~val.long_hold].assign(repeat=lambda d: d["repeat_distance"])
    det = calibrate(cl, ("twin", "soc_check", "repeat"), cfg["budget"])
    thr = {c: threshold_at_fpr(cl[c].dropna(), 0.01) for c in DETS[1:]}
    g = test[~test.long_hold].assign(repeat=lambda d: d["repeat_distance"])
    g = g.assign(fused=det.score(g), alarm_fused=det.alarm(g), group="ONORI")
    for c in DETS[1:]:
        g[f"alarm_{c}"] = g[c] > thr[c]
    return g


def boot(g: pd.DataFrame, rng) -> pd.DataFrame:
    """Per cell, the finite scores of each detector on clean cycles and on each (mode, attack, magnitude) case."""
    cells = g.cell.unique()
    keys = sorted({k for k in g.loc[g["mode"] != "clean", ["mode", "attack", "magnitude"]].itertuples(index=False, name=None)})  # noqa: E501
    pc = {}
    for c, x in g.groupby("cell"):
        cl = x[x["mode"] == "clean"]
        att = {k: xx for k, xx in x[x["mode"] != "clean"].groupby(["mode", "attack", "magnitude"])}
        pc[c] = {d: (cl[d].to_numpy(float), {k: att[k][d].to_numpy(float) for k in att}, cl[f"alarm_{d}"].to_numpy(bool))  # noqa: E501
                 for d in DETS}
    rows = []
    for b in range(N_BOOT + 1):
        pick = cells if b == 0 else rng.choice(cells, len(cells), replace=True)
        row = {"b": b}
        for d in DETS:
            cl = np.concatenate([pc[c][d][0] for c in pick])
            cl = np.sort(cl[np.isfinite(cl)])
            per_mode = {}
            for k in keys:
                a = np.concatenate([pc[c][d][1].get(k, np.empty(0)) for c in pick])
                per_mode.setdefault(k[0], []).append(auc(cl, a[np.isfinite(a)]))
            for m, v in per_mode.items():
                row[f"auc_{d}|{m}"] = np.nanmean(v)
            row[f"fa_{d}"] = float(np.concatenate([pc[c][d][2] for c in pick]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    prim = primary_scores()
    sets = {grp: g for grp, g in prim.groupby("group")}
    sets["ONORI"] = drive_scores()
    ref = pd.read_csv(OUT / "m3_primary/primary_by_mode.csv").set_index(["group", "mode"])
    drv = pd.read_csv(OUT / "m3_drive/drive_by_mode.csv").query("rule == 'in-domain, holds apart'").set_index("mode")
    rows = []
    for grp, g in sets.items():
        bt = boot(g, rng)
        point, rest = bt.iloc[0], bt.iloc[1:]
        for col in bt.columns[1:]:
            if col.startswith("auc_"):
                d, m = col[4:].split("|")
                saved = drv.loc[m, f"auc_{d}"] if grp == "ONORI" else ref.loc[(grp, m), f"auc_{d}"]
                assert abs(point[col] - saved) < 1e-6, (grp, col, point[col], saved)
                kind = "auc"
            else:
                d, m, kind = col[3:], "clean", "false_alarm"
            lo, hi = np.nanpercentile(rest[col], [2.5, 97.5])
            rows.append({"group": grp, "cells": g.cell.nunique(), "metric": kind, "detector": d, "mode": m,
                         "point": point[col], "lo": lo, "hi": hi})
        print(grp, g.cell.nunique(), "cells done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "m3_primary/bootstrap_ci.csv", index=False)
    print(res[res.detector == "fused"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
