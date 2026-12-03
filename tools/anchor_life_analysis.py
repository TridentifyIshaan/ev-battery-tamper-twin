"""Anchor twin over full lives and the anchor check before a re-baseline (faculty review of Draft 12, #3, #4).

Reads the saved per-cycle scores of Notebook 48 (outputs/m3_long) and writes
outputs/m3_long/anchor_life.csv (anchor false alarms by cycles since anchoring) and
outputs/m3_long/rebaseline_check.csv (re-baselines of the recovery rule and how many the
anchor would have refused: the anchor alarmed on at least one of the K rejected cycles).
The check is evaluated at each re-baseline event of the recorded recovery run; a refused
re-baseline is referred to the operator, so the later trajectory is not re-simulated.

    .venv/bin/python tools/anchor_life_analysis.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "m3_long"
K = 5
THR = json.loads((OUT / "long_config.json").read_text())["thresholds"]
BINS = [0, 25, 50, 100, 200, 400, 10_000]
LABELS = ["0-24", "25-49", "50-99", "100-199", "200-399", "400+"]


def refused(df: pd.DataFrame, unit: str, tkey) -> np.ndarray:
    out = []
    for _, g in df.groupby(unit):
        g = g.sort_values("position")
        a = (g.anchor > THR[f"{tkey(g)}/anchor"]).to_numpy()
        for j in np.where(g.recovered.to_numpy())[0]:
            out.append(bool(a[max(0, j - K + 1):j + 1].any()))
    return np.array(out, dtype=bool)


def main():
    life = pd.read_parquet(OUT / "tierc_life_scores.parquet")
    life = life[life.k == K]
    rows = []
    for gate, g in life.groupby("gate"):
        tk = g.tkey.iloc[0]
        g = g.assign(fa=g.anchor > THR[f"{tk}/anchor"],
                     since=pd.cut(g.position - 2, BINS, right=False, labels=LABELS))
        for (ds, b), h in g.groupby(["dataset", "since"], observed=True):
            rows.append({"gate": gate, "dataset": ds, "cycles_since_anchor": b, "cycles": len(h),
                         "anchor_false_alarm": float(h.fa.mean())})
    pd.DataFrame(rows).to_csv(OUT / "anchor_life.csv", index=False)

    rows = []
    for (gate, ds), g in life.groupby(["gate", "dataset"]):
        x = refused(g, "cell", lambda h: h.tkey.iloc[0])
        rows.append({"case": f"Tier C, {gate}", "dataset": ds, "rate_mV_per_cycle": 0.0, "units": g.cell.nunique(),
                     "cycles": len(g), "rebaselines": len(x), "refused": int(x.sum())})
    drift = pd.read_parquet(OUT / "long_drift_test_scores.parquet")
    for (grp, rate), g in drift.groupby(["group", "rate"]):
        x = refused(g, "unit", lambda h: h.group.iloc[0])
        rows.append({"case": "30-cycle runs, own gate", "dataset": grp, "rate_mV_per_cycle": float(rate),
                     "units": g.unit.nunique(), "cycles": len(g), "rebaselines": len(x), "refused": int(x.sum())})
    pd.DataFrame(rows).to_csv(OUT / "rebaseline_check.csv", index=False)
    print(pd.read_csv(OUT / "anchor_life.csv").to_string(index=False))
    print(pd.read_csv(OUT / "rebaseline_check.csv").to_string(index=False))


if __name__ == "__main__":
    main()
