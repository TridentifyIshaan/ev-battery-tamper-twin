"""Trust-aware SoH with the fused detector on consecutive cycles (faculty review of Draft 12, #11).

Supplementary Section S9 gated SoH with the twin alone on stored cycles. Here the gate is the
fused detector of Notebook 45 (twin, SoC check, repeat check; 1 % union budget per dataset)
on the consecutive-cycle test cells of HUST and XJTU. The SoH model is the one of Notebook 25
(gradient boosting retrained on the training cells with the Notebook 13 window). Each cycle is
scored clean and under every attack of Notebook 25 from the first sample; the Q(V) curves are
rebuilt from the received samples, with the charge integrated from the received current. The
mean temperature input is the cell's median (no attack touches temperature, and the same value
enters the clean and the attacked estimate). Reported per attack: share of harmful estimates
(|shift| > 1 pp), share withheld, share harmful and released, and the 95th percentile of
|shift| over released estimates.

    .venv/bin/python tools/soh_gate_fused.py     # writes outputs/m2_gate_fused/
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.bundle import DATASET_CHEMISTRY, V_GRID, load_bundle  # noqa: E402
from battery_loader.fused import calibrate, evaluate_cell_fused  # noqa: E402
from battery_loader.soh_curves import (choose_band, curve_features, features_from_curves,  # noqa: E402
                                       label_cycles, make_models, stream_curves)

OUT = ROOT / "outputs" / "m2_gate_fused"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "outputs" / "m3_fused" / "fused_config.json").read_text())
TWIN_KW, REPEAT, BUDGET = CFG["twin_kw"], CFG["repeat_score"], CFG["budget"]
ATTACKS = {"voltage_bias_mV": (10, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
           "current_offset_pct": (2,), "coordinated_pct": (5, 10), "voltage_freeze": (1,)}
HARM = 1.0
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))


def train_models():
    b = load_bundle(ROOT / "outputs" / "real_bundle")
    cyc = label_cycles(b)
    models = {}
    for ds in ("HUST", "XJTU"):
        tr = cyc[(cyc.dataset == ds) & (cyc.split == "train")]
        band = choose_band(b, tr.row.to_numpy())
        X = curve_features(b, tr, band)
        keep = np.isfinite(X).any(0) & (np.nanstd(X, axis=0) > 1e-12)
        models[ds] = (make_models()["Gradient boosting"].fit(X[:, keep], tr.soh), band, keep,
                      V_GRID[DATASET_CHEMISTRY[ds]])
    return models


def soh_hook(model, band, keep, grid, temp):
    def est(t, v, i, sign):
        ch, di, ic, idis = stream_curves(t, v, i, sign, grid)
        X = features_from_curves(ch[None], di[None], np.array([[temp, ic, idis]]), band)
        return float(model.predict(X[:, keep])[0])

    def hook(ctx):
        sign = ctx["tw"].dis_sign
        try:
            clean = est(ctx["t"], ctx["v"], ctx["i"], sign)
            att = est(ctx["t"], ctx["vv"], ctx["ii"], sign)
        except Exception:  # noqa: BLE001 - a cycle whose curves cannot be rebuilt is skipped
            return {"soh_clean": np.nan, "soh_shift": np.nan}
        return {"soh_clean": clean, "soh_shift": att - clean}
    return hook


def run_cell(stream, cell, models, temp):
    model, band, keep, grid = models[cell.split("/")[0]]
    return evaluate_cell_fused(stream, cell, ATTACKS, ("start",), TWIN_KW, (),
                               case_hook=soh_hook(model, band, keep, grid, temp))


def main():
    models = train_models()
    b = load_bundle(ROOT / "outputs" / "real_bundle_runs")
    audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
    cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"])
                           & (audit.runs_strictly_consecutive == True)])  # noqa: E712
    cells = [c for c in b.manifest["splits"]["test"] if c in cons and c.startswith(("HUST/", "XJTU/"))
             and not c.startswith("XJTU/RW_")]
    temps = b.cycles.groupby("cell").temp_mean_C.median()
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cells)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(run_cell)(groups[c], c, models, float(np.nan_to_num(temps.get(c, 25.0), nan=25.0)))
                                    for c in cells)
    df = pd.DataFrame([r for p in parts for r in p])
    fval = pd.read_parquet(ROOT / "outputs" / "m3_fused" / "fused_val_scores.parquet")
    det = {ds: calibrate(g[g["mode"] == "clean"].assign(repeat=lambda d: d[REPEAT[ds]]),
                         ("twin", "soc_check", "repeat"), BUDGET) for ds, g in fval.groupby("dataset")}
    df = pd.concat([g.assign(alarm=det[ds].alarm(g.assign(repeat=g[REPEAT[ds]]))) for ds, g in df.groupby("dataset")])
    df.to_parquet(OUT / "soh_gate_fused_scores.parquet", index=False)
    rows = []
    for (ds, fam, mag), g in df.dropna(subset=["soh_shift"]).groupby(["dataset", "attack", "magnitude"]):
        a = g.soh_shift.abs()
        rel = a[~g.alarm.to_numpy()]
        rows.append({"dataset": ds, "attack": fam, "magnitude": mag, "cycles": len(g),
                     "median_abs_shift_pp": float(a.median()), "p95_abs_shift_pp": float(a.quantile(0.95)),
                     "harmful": float((a > HARM).mean()), "withheld": float(g.alarm.mean()),
                     "harmful_released": float(((a > HARM) & ~g.alarm).mean()),
                     "p95_abs_shift_released_pp": float(rel.quantile(0.95)) if len(rel) else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "soh_gate_fused_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
