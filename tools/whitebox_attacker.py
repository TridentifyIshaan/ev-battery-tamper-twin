"""White-box attacker against the fused detector (faculty review of Draft 12, M4 and #2).

The OCV-consistent attacker of Notebook 49 moves the voltage with a *typical* cell's curve.
Here the attacker has read the same history cycles as the defender from the bus or cloud
and fits the cell's own twin: it scales the current by 1 + eps from the first sample and
adds twin(I_falsified) - twin(I) to the voltage, using the defender's fitted twin itself
(the worst case: identical data, identical fit). Scored by the fused detector of Notebook 45
on the consecutive-cycle test cells of HUST and XJTU, with the anchor twin of the cell
(fitted once on its first two cycles) as a reference the attacker has not read.

    .venv/bin/python tools/whitebox_attacker.py      # writes outputs/m3_whitebox/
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
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.detect import roc_auc  # noqa: E402
from battery_loader.fused import calibrate, evaluate_cell_fused  # noqa: E402

OUT = ROOT / "outputs" / "m3_whitebox"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "outputs" / "m3_fused" / "fused_config.json").read_text())
TWIN_KW, REPEAT, BUDGET = CFG["twin_kw"], CFG["repeat_score"], CFG["budget"]
EPS = (0.01, 0.02, 0.05, 0.10, 0.25)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))


def whitebox_cases(tw, t, v, i):
    out = []
    base = tw.predict(t, i)
    for eps in EPS:
        i_f = i * (1.0 + eps)
        v_f = v + (tw.predict(t, i_f) - base)
        out.append(("start", "whitebox_pct", 100.0 * eps, 0.0, v_f, i_f))
    return out


def main():
    b = load_bundle(ROOT / "outputs" / "real_bundle_runs")
    audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
    cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"])
                           & (audit.runs_strictly_consecutive == True)])  # noqa: E712
    cells = [c for c in b.manifest["splits"]["test"] if c in cons and c.startswith(("HUST/", "XJTU/"))
             and not c.startswith("XJTU/RW_")]
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cells)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_fused)(
        groups[c], c, {}, ("start",), TWIN_KW, (), extra_cases=whitebox_cases) for c in cells)
    df = pd.DataFrame([r for p in parts for r in p])
    df.to_parquet(OUT / "whitebox_test_scores.parquet", index=False)

    fval = pd.read_parquet(ROOT / "outputs" / "m3_fused" / "fused_val_scores.parquet")
    det = {ds: calibrate(g[g["mode"] == "clean"].assign(repeat=lambda d: d[REPEAT[ds]]),
                         ("twin", "soc_check", "repeat"), BUDGET) for ds, g in fval.groupby("dataset")}
    rows = []
    for ds, g in df.groupby("dataset"):
        g = g.assign(repeat=g[REPEAT[ds]])
        w = det[ds].which(g)
        g = g.assign(fused=det[ds].score(g), alarm=w.any(axis=1).to_numpy(),
                     **{f"alarm_{c}": w[c].to_numpy() for c in w.columns})
        cl = g[g["mode"] == "clean"]
        rows.append({"dataset": ds, "gain_pct": 0.0, "n": len(cl), "rate_fused": float(cl.alarm.mean()),
                     **{f"rate_{c}": float(cl[f"alarm_{c}"].mean()) for c in ("twin", "soc_check", "repeat")}})
        for m, gg in g[g.attack == "whitebox_pct"].groupby("magnitude"):
            rows.append({"dataset": ds, "gain_pct": m, "n": len(gg),
                         **{f"auc_{d}": roc_auc(cl[d].dropna(), gg[d].dropna()) for d in ("fused", "twin", "soc_check", "repeat")},
                         "rate_fused": float(gg.alarm.mean()),
                         **{f"rate_{c}": float(gg[f"alarm_{c}"].mean()) for c in ("twin", "soc_check", "repeat")}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "whitebox_fused.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
