"""SoH-aware thresholds for the fused detector (open item: false alarms on deeply aged cells).

The fused detector uses one threshold per component for the whole life of a cell. Clean
scores grow as a cell ages (the history describes the evaluated cycle less well), so the
long-cycled SDU control cells raise 15 % false alarms. Here each component threshold rises
linearly with the cell's capacity fade d = 100 - SoH (in points):

    thr_c(d) = q_c + s_c * min(d, d_max)

with q_c and s_c a linear quantile regression of the component's clean validation scores on
d at the level 1 - alpha, and alpha chosen (bisection, as fused.calibrate) so that the union
alarm rate on the clean validation cycles is at the 1 % budget. d_max is the largest fade on
the validation cells: beyond it the threshold is held, not extrapolated. Fitted on the
validation cells only (pooled HUST + XJTU for the Tier C cells, per dataset for the test
cells), then scored once on Tier C and on the held-out HUST and XJTU test cells. SoH is the
capacity-based label of the evaluated cycle; in operation it would be the cell's last
released SoH estimate, which moves little between consecutive cycles.

    .venv/bin/python tools/soh_aware_thresholds.py     # writes outputs/m3_soh_aware/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.fused import calibrate  # noqa: E402
from battery_loader.soh_curves import cycle_soh  # noqa: E402

OUT = ROOT / "outputs" / "m3_soh_aware"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "outputs" / "m3_fused" / "fused_config.json").read_text())
REPEAT, BUDGET = CFG["repeat_score"], CFG["budget"]
COMP = ("twin", "soc_check", "repeat")


class SohAwareDetector:
    def __init__(self, clean: pd.DataFrame, budget: float = BUDGET, iters: int = 40):
        clean = clean.dropna(subset=["fade"])
        self.d_max = float(clean.fade.max())
        x = clean.fade.clip(lower=0.0).to_numpy()[:, None]
        self.comps = [c for c in COMP if np.isfinite(clean[c]).any()]
        lo, hi = 0.0, budget
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            fpr = self._fit(clean, x, mid)[0]
            lo, hi = (mid, hi) if fpr <= budget else (lo, mid)
        self.union_fpr, self.coef = self._fit(clean, x, lo)
        self.alpha = lo

    def _fit(self, clean, x, alpha):
        coef = {}
        for c in self.comps:
            y = clean[c].to_numpy(float)
            ok = np.isfinite(y)
            q = QuantileRegressor(quantile=1.0 - alpha, alpha=0.0, solver="highs").fit(x[ok], y[ok])
            coef[c] = (float(q.intercept_), max(float(q.coef_[0]), 0.0))   # never lower with age
        return float(self._alarm(clean, coef).mean()), coef

    def thresholds(self, df, coef=None):
        coef = coef or self.coef
        d = df.fade.clip(lower=0.0, upper=self.d_max).fillna(0.0).to_numpy()
        return {c: a + s * d for c, (a, s) in coef.items()}

    def _alarm(self, df, coef):
        thr = self.thresholds(df, coef)
        out = np.zeros(len(df), bool)
        for c in thr:
            x = df[c].to_numpy(float)
            out |= np.isfinite(x) & (x > thr[c])
        return out

    def alarm(self, df):
        return self._alarm(df, self.coef)


def main():
    b = load_bundle(ROOT / "outputs" / "real_bundle_runs")
    cyc = b.cycles[["cell", "cycle", "capacity"]].copy()
    cyc["soh"] = cycle_soh(b.cycles)
    soh = cyc.set_index(["cell", "cycle"]).soh

    def with_fade(df, key):
        df = df.assign(repeat=df[REPEAT[key]])
        s = soh.reindex(pd.MultiIndex.from_arrays([df.cell, df.cycle])).to_numpy()
        return df.assign(soh=s, fade=100.0 - s)

    val = pd.read_parquet(ROOT / "outputs" / "m3_fused" / "fused_val_scores.parquet")
    val = val[val["mode"] == "clean"]
    fixed, aware = {}, {}
    for key, g in list(val.groupby("dataset")) + [("pooled", val)]:
        g = with_fade(g, key)
        fixed[key] = calibrate(g, COMP, BUDGET)
        aware[key] = SohAwareDetector(g)
    rows = []
    for name in ("test", "tier_c"):
        df = pd.read_parquet(ROOT / "outputs" / "m3_primary" / f"primary_{name}_scores.parquet")
        for ds, g in df.groupby("dataset"):
            key = ds if (name == "test" and ds in fixed) else "pooled"
            g = with_fade(g, key)
            cl = (g["mode"] == "clean").to_numpy()
            fa_f, fa_a = fixed[key].alarm(g), aware[key].alarm(g)
            low = cl & (g.soh < 85).to_numpy()
            rows.append({"cells": name, "dataset": ds, "detector": key, "clean_cycles": int(cl.sum()),
                         "soh_min": float(g.soh[cl].min()),
                         "share_below_val_range": float((g.fade[cl] > aware[key].d_max).mean()),
                         "fa_fixed": float(fa_f[cl].mean()), "fa_soh_aware": float(fa_a[cl].mean()),
                         "fa_fixed_soh_below_85": float(fa_f[low].mean()) if low.any() else np.nan,
                         "fa_aware_soh_below_85": float(fa_a[low].mean()) if low.any() else np.nan,
                         "detect_fixed": float(fa_f[~cl].mean()) if (~cl).any() else np.nan,
                         "detect_soh_aware": float(fa_a[~cl].mean()) if (~cl).any() else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "soh_aware_summary.csv", index=False)

    # Where the SDU false alarms fall: by SoH range and by test protocol (median charge current).
    sdu = pd.read_parquet(ROOT / "outputs" / "m3_primary" / "primary_tier_c_scores.parquet")
    sdu = with_fade(sdu[(sdu["mode"] == "clean") & (sdu.dataset == "SDU")], "pooled")
    w = fixed["pooled"].which(sdu)
    sdu = sdu.assign(alarm=w.any(axis=1).to_numpy(), **{f"alarm_{c}": w[c].to_numpy() for c in w.columns})
    i_chg = b.cycles[b.cycles.dataset == "SDU"].groupby("cell").i_chg_mean_A.median().round(1)
    sdu = sdu.assign(charge_A=sdu.cell.map(i_chg), soh_range=pd.cut(sdu.soh, [0, 80, 90, 95, 200],
                                                                     labels=["<80", "80-90", "90-95", ">95"]))
    parts = []
    for by in ("soh_range", "charge_A"):
        t = sdu.groupby(by, observed=True).agg(cells=("cell", "nunique"), cycles=("alarm", "size"),
                                               fa=("alarm", "mean"),
                                               fa_twin=("alarm_twin", "mean"), fa_soc=("alarm_soc_check", "mean"))
        parts.append(t.reset_index().rename(columns={by: "group"}).assign(by=by))
    pd.concat(parts).to_csv(OUT / "sdu_false_alarm_breakdown.csv", index=False)
    print(pd.concat(parts).round(3).to_string(index=False))
    (OUT / "soh_aware_config.json").write_text(json.dumps(
        {k: {"alpha": d.alpha, "union_fpr_val": d.union_fpr, "fade_max": d.d_max,
             "coef": {c: {"intercept": a, "slope_per_point": s} for c, (a, s) in d.coef.items()}}
         for k, d in aware.items()}, indent=1))
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    for k, d in aware.items():
        print(k, "alpha", round(d.alpha, 5), "union FPR", round(d.union_fpr, 4), "fade_max", round(d.d_max, 1),
              {c: (round(a, 2), round(s, 3)) for c, (a, s) in d.coef.items()})


if __name__ == "__main__":
    main()
