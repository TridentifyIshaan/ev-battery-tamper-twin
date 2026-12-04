"""Clean false alarms of the fused detector and its components at the 1 % union budget on the
consecutive-cycle test cells of Notebook 49 (the clean row of Supplementary Table S6, review #6).

    .venv/bin/python tools/adaptive_clean_rates.py   # writes outputs/m5_m6_onset_free/ocv_consistent_clean.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.fused import calibrate  # noqa: E402

OUT_ROOT = ROOT / "outputs"
CFG = json.loads((OUT_ROOT / "m3_fused" / "fused_config.json").read_text())
REPEAT, BUDGET = CFG["repeat_score"], CFG["budget"]
fval = pd.read_parquet(OUT_ROOT / "m3_fused" / "fused_val_scores.parquet")
det = {ds: calibrate(g[g["mode"] == "clean"].assign(repeat=lambda d: d[REPEAT[ds]]), ("twin", "soc_check", "repeat"), BUDGET)
       for ds, g in fval.groupby("dataset")}
te = pd.read_parquet(OUT_ROOT / "m5_m6_onset_free" / "of_test_scores.parquet")
rows = []
for ds, g in te[te["mode"] == "clean"].groupby("dataset"):
    w = det[ds].which(g.assign(repeat=g[REPEAT[ds]]))
    rows.append({"dataset": ds, "n": len(g), "rate_fused": float(w.any(axis=1).mean()),
                 **{f"rate_{c}": float(w[c].mean()) for c in w.columns}})
pd.DataFrame(rows).to_csv(OUT_ROOT / "m5_m6_onset_free" / "ocv_consistent_clean.csv", index=False)
print(pd.DataFrame(rows))
