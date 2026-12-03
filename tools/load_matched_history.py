"""Load-matched history under randomized usage (faculty review of Draft 12, M25).

Under randomized usage (NASA random walk) the load changes every cycle, so the two previous
cycles do not describe the evaluated one and every model-based detector is at chance
(Section VI-C). Here the history is instead the two earlier cycles of the cell whose load
is closest to the evaluated cycle's: a signature of duration, mean and spread of |I|, the
share of time on charge and the 10/50/90 % quantiles of the current, standardised per cell
over its earlier cycles. The archive is the cell's own earlier received cycles only.

Scored as in Section VI-C (twin and SoC check, onset-free, every attack of Table I at every
onset), once with the two previous cycles and once with the load-matched pair, on the NASA
random-usage cells and the XJTU random-walk cells. AUC only (the pooled thresholds belong to
the two-previous-cycles history).

    .venv/bin/python tools/load_matched_history.py    # writes outputs/m3_load_matched/
"""
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.baselines import ChargeLookup, soc_reference  # noqa: E402
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.detect import (ARX, ONSET_MODES, _blocks_score, _r0, _with_prior, apply_attack,  # noqa: E402
                                   history_reference, onset_for, roc_auc, twin_score_blind)
from battery_loader.twin import cell_cycles, fit_twin  # noqa: E402

OUT = ROOT / "outputs" / "m3_load_matched"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "outputs" / "m3_fused" / "fused_config.json").read_text())
TWIN_KW = CFG["twin_kw"]
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))


def signature(t, i):
    a = np.abs(i)
    return np.array([t[-1] - t[0], a.mean(), a.std(), float((i > 0).mean()), *np.quantile(i, [0.1, 0.5, 0.9])])


def score_cell(stream, cell):
    rows = []
    for r, part in (stream.groupby("run", sort=True) if "run" in stream else [(0, stream)]):
        cyc = cell_cycles(part, cell)
        ks = [k for k in sorted(cyc) if len(cyc[k][0]) >= 40 and np.isfinite(cyc[k][1]).all()
              and np.isfinite(cyc[k][2]).all()]
        sig = np.array([signature(cyc[k][0], cyc[k][2]) for k in ks]) if ks else np.zeros((0, 7))
        prev_r0 = {"previous": None, "load_matched": None}
        for j in range(2, len(ks)):
            mu, sd = sig[:j].mean(axis=0), sig[:j].std(axis=0) + 1e-9
            dist = np.linalg.norm((sig[:j] - sig[j]) / sd, axis=1)
            picks = {"previous": [j - 2, j - 1], "load_matched": sorted(np.argsort(dist)[:2].tolist())}
            t, v, i, _ = cyc[ks[j]]
            rng = np.random.default_rng([0, int(ks[j]), zlib.crc32(cell.encode())])
            cases = [("clean", "clean", 0.0, v, i)]
            for mode in ONSET_MODES:
                for f, ms in ATT.items():
                    for m in ms:
                        onset, developed = onset_for(mode, len(t), rng)
                        cases.append((mode, f, m, None, None, onset, developed))
            for name, idx in picks.items():
                hist = [cyc[ks[q]][:3] for q in idx]
                try:
                    tw = fit_twin(hist, **_with_prior(TWIN_KW, prev_r0[name]))
                    prev_r0[name] = _r0(tw)
                    ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
                    look = ChargeLookup(hist, tw.dis_sign)
                    smed, smad = soc_reference(hist, tw.dis_sign)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                r0 = float(abs(tw.coef[-1 - len(tw.taus)])) if len(tw.coef) > len(tw.taus) else 0.0
                for c in cases:
                    if c[0] == "clean":
                        mode, fam, mag, vv, ii = c
                    else:
                        mode, fam, mag, _, _, onset, developed = c
                        vv, ii = apply_attack(v, i, fam, mag, onset, r0, developed)
                    rows.append({"cell": cell, "dataset": "XJTU_RW" if "/RW_" in cell else cell.split("/")[0],
                                 "history": name, "cycle": ks[j], "mode": mode, "attack": fam, "magnitude": mag,
                                 "load_distance": float(np.mean(dist[idx])), "fit_rmse_mV": tw.fit_rmse_mV,
                                 "twin": twin_score_blind(tw, ref, t, vv, ii, "none"),
                                 "soc_check": _blocks_score((look.disagreement(t, vv, ii) - smed) / smad)})
    return rows


def main():
    b = load_bundle(ROOT / "outputs" / "real_bundle_runs")
    audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
    timed = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & audit.runs.notna()])
    cells = sorted({c for c in b.manifest["splits"].get("field", []) if c in timed and not c.startswith("CALCE")}
                   | {c for s in ("train", "val", "test") for c in b.manifest["splits"].get(s, []) if c.startswith("XJTU/RW_")})
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cells)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(score_cell)(groups[c], c) for c in cells if c in groups)
    df = pd.DataFrame([r for p in parts for r in p])
    df.to_parquet(OUT / "load_matched_scores.parquet", index=False)
    rows = []
    for (ds, h), g in df.groupby(["dataset", "history"]):
        cl, at = g[g["mode"] == "clean"], g[g["mode"] != "clean"]
        for (mode,), a in at.groupby(["mode"]):
            rows.append({"dataset": ds, "history": h, "onset": mode, "cells": g.cell.nunique(), "clean_cycles": len(cl),
                         "median_fit_rmse_mV": float(cl.fit_rmse_mV.median()),
                         "median_load_distance": float(cl.load_distance.median()),
                         **{f"auc_{c}": float(np.mean([roc_auc(cl[c].dropna(), aa[c].dropna())
                                                       for _, aa in a.groupby(["attack", "magnitude"])]))
                            for c in ("twin", "soc_check")}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "load_matched_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
