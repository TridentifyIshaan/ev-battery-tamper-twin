"""Twin-validity check with fallback to the SoC and repeat checks (faculty review of Draft 12, #9).

The twin is not identifiable on some cells (RWTH: fit error about 130 mV on every cycle).
Rule, fixed on validation cells only: the twin is valid for a cycle when its fit error on the
two history cycles is at most the 99th percentile of clean validation cycles (the larger of
HUST and XJTU); otherwise it leaves the fused union and the cycle is scored by the SoC
check and the repeat check at their fused thresholds. Applied to the saved scores of
Notebook 46 (test, Tier C and field cells); the thresholds are unchanged.

    .venv/bin/python tools/twin_validity.py      # writes outputs/m3_twin_validity/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.fused import calibrate  # noqa: E402

OUT = ROOT / "outputs" / "m3_twin_validity"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "outputs" / "m3_fused" / "fused_config.json").read_text())
REPEAT, BUDGET = CFG["repeat_score"], CFG["budget"]
COMP = ("twin", "soc_check", "repeat")


def main():
    val = pd.read_parquet(ROOT / "outputs" / "m3_fused" / "fused_val_scores.parquet")
    vc = val[val["mode"] == "clean"]
    tau = float(max(g.fit_rmse_mV.quantile(0.99) for _, g in vc.groupby("dataset")))
    det = {ds: calibrate(g.assign(repeat=g[REPEAT[ds]]), COMP, BUDGET) for ds, g in vc.groupby("dataset")}
    det["pooled"] = calibrate(vc.assign(repeat=vc[REPEAT["pooled"]]), COMP, BUDGET)
    rows = []
    for name in ("test", "tier_c", "field"):
        df = pd.read_parquet(ROOT / "outputs" / "m3_primary" / f"primary_{name}_scores.parquet")
        if name == "field":
            df = df[~df.dataset.str.startswith("CALCE")]
        for ds, g in df.groupby("dataset"):
            key = ds if (name == "test" and ds in det) else "pooled"
            g = g.assign(repeat=g[REPEAT[key]])
            w = det[key].which(g)
            valid = (g.fit_rmse_mV <= tau).to_numpy()
            base = w.any(axis=1).to_numpy()
            fall = (w["twin"].to_numpy() & valid) | w["soc_check"].to_numpy() | w["repeat"].to_numpy()
            cl = (g["mode"] == "clean").to_numpy()
            rows.append({"cells": name, "dataset": ds, "detector": key, "clean_cycles": int(cl.sum()),
                         "twin_invalid_share": float((~valid[cl]).mean()),
                         "fa_fused": float(base[cl].mean()), "fa_with_validity": float(fall[cl].mean()),
                         "detect_fused": float(base[~cl].mean()) if (~cl).any() else np.nan,
                         "detect_with_validity": float(fall[~cl].mean()) if (~cl).any() else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "twin_validity.csv", index=False)
    (OUT / "twin_validity_config.json").write_text(json.dumps({"fit_rmse_limit_mV": tau}, indent=1))
    pd.set_option("display.width", 250)
    print(f"validity limit {tau:.1f} mV")
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
