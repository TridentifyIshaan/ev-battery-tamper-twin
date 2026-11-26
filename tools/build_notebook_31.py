"""Generate notebooks/31_tier_c_drift.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Genuine Ageing as a Negative Control: Twin Drift and False Alarms by SoH Range

The 60 Tier C cells (RWTH, SDU, SNL LFP, UL-Purdue) are genuinely aged and never attacked, so every alarm on them is false. This notebook looks at them more closely than the single false-alarm table of Notebook 19:

* how the fitted twin parameters drift with ageing: the ohmic resistance R0 (relative to the cell's first fit) and two numbers describing the fitted open-circuit curve (its span from the first to the last knot, and its value at the middle knot), against the cell's SoH;
* whether refitting follows the drift without alarms: the onset-free twin score and the combined detector (twin or range check) on the same clean cycles, by SoH range (above 95 %, 90 to 95 %, 85 to 90 %, below 85 %);
* what refitting buys: the same scores for a **frozen** twin fitted once on the cell's first two regular cycles.

Protocol: every evaluated stored cycle is scored with a twin fitted on its two previous regular stored cycles, the history reference and the alarm thresholds of Notebook 19 (the larger of the HUST and XJTU validation thresholds, because Tier C has no validation cells). SoH is the cycle's capacity over the cell's reference capacity (median of complete cycles 2 to 11, leaving out merged cycles); a merged cycle (two test cycles segmented as one, with about twice the capacity and duration of its neighbours) has no SoH; cycles without a capacity value are left out of the SoH table but kept in the drift plots."""),
code("""import sys, os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from IPython.display import Image, display
warnings.filterwarnings("ignore")

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.detect import ARX, blind_cases, history_reference, limits_score, twin_score_blind
from battery_loader.soh_curves import cycle_soh, merged_cycles
from battery_loader.twin import cell_cycles, fit_twin
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_tier_c"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
THR = json.loads((OUTPUTS / "m3_onset" / "onset_config.json").read_text())["thresholds"]
THR_TWIN = max(THR["HUST/twin"], THR["XJTU/twin"]); THR_LIM = max(THR["HUST/limits"], THR["XJTU/limits"])
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
STREAM_CELLS = set(b.streams.cell.unique())
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
ctrl = [c for c in b.manifest["splits"]["control"] if c in timed and c in STREAM_CELLS]
cyc = b.cycles.copy(); cyc["soh"] = cycle_soh(cyc)   # NaN for merged cycles (two test cycles segmented as one)
print(f"merged cycles left without SoH: {int(merged_cycles(cyc[cyc.cell.isin(ctrl)]).sum())}")
SOH = cyc.set_index(["cell", "cycle"]).soh
print(f"{len(ctrl)} Tier C cells; thresholds twin {THR_TWIN:.1f}, range check {THR_LIM:.1f}")"""),
code("""def _cell(stream, cell):
    rows = []
    cy = cell_cycles(stream, cell); ks = sorted(cy)
    dur = np.array([cy[k][0][-1] - cy[k][0][0] for k in ks]); typ = float(np.median(dur))
    reg = [k for k, d in zip(ks, dur) if typ > 0 and 0.5 * typ <= d <= 1.5 * typ and len(cy[k][0]) >= 40]
    first = None
    if len(reg) >= 2:
        h0 = [cy[k][:3] for k in reg[:2]]
        try:
            tw0 = fit_twin(h0, **TWIN_KW); ref0 = history_reference(tw0, ARX.fit(h0), h0, "none", ekf=False)
        except np.linalg.LinAlgError:
            tw0 = None
    for base, hist, tw, (t, v, i), _ in blind_cases(stream, cell, {}, (), 2, TWIN_KW, None):
        ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
        n = len(tw.knots); r0_signed = float(tw.coef[n]); r0 = abs(r0_signed); ocv = tw.coef[:n]
        hist_v = np.concatenate([h[1] for h in hist])
        row = {"cell": cell, "dataset": cell.split("/")[0], "cycle": base["cycle"], "r0_mohm": r0 * 1000.0, "r0_signed_mohm": r0_signed * 1000.0,
               "ocv_span_V": float(ocv[-1] - ocv[0]), "ocv_mid_V": float(ocv[n // 2]), "fit_rmse_mV": tw.fit_rmse_mV,
               "twin": twin_score_blind(tw, ref, t, v, i, "none"), "limits": limits_score(hist_v, v, 0)}
        row["frozen"] = twin_score_blind(tw0, ref0, t, v, i, "none") if tw0 is not None else np.nan
        rows.append(row)
    return rows
t0 = time.time()
groups = {c: g for c, g in b.streams[b.streams.cell.isin(ctrl)].groupby("cell")}
res = pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(_cell)(groups[c], c) for c in ctrl) for r in p])
res["soh"] = [SOH.get((c, k), np.nan) for c, k in zip(res.cell, res.cycle)]
_first = res.groupby("cell").r0_mohm.transform("first")
res["r0_rel"] = (res.r0_mohm / _first).where(_first > 0.5)   # undefined when the first fit is ~0 (R0 at its bound)
res["alarm_twin"] = res.twin > THR_TWIN
res["alarm_combined"] = res.alarm_twin | (res.limits > THR_LIM)
res["alarm_frozen"] = res.frozen > THR_TWIN
res.to_csv(OUT_DIR / "tier_c_cycles.csv", index=False)
print(f"{len(res)} scored cycles of {res.cell.nunique()} cells ({time.time() - t0:.0f} s); with SoH: {res.soh.notna().sum()}")"""),
code("""BINS = [(">95 %", 95, 1e9), ("90 to 95 %", 90, 95), ("85 to 90 %", 85, 90), ("<85 %", -1e9, 85)]
def soh_bin(x):
    for name, lo, hi in BINS:
        if lo <= x < hi:
            return name
    return None
r = res[res.soh.notna()].copy(); r["soh_range"] = r.soh.map(soh_bin)
def tab(df):
    return pd.Series({"cycles": len(df), "cells": df.cell.nunique(), "twin": df.alarm_twin.mean(), "combined": df.alarm_combined.mean(),
                      "frozen twin": df.alarm_frozen.mean(), "median fit error (mV)": df.fit_rmse_mV.median()})
by = r.groupby("soh_range").apply(tab).reindex([b_[0] for b_ in BINS])
by_ds = r.groupby(["dataset", "soh_range"]).apply(tab)
allr = tab(res)
by.to_csv(OUT_DIR / "tier_c_by_soh.csv"); by_ds.to_csv(OUT_DIR / "tier_c_by_dataset_soh.csv")
sp = {}
for ds, g in res[res.soh.notna()].groupby("dataset"):
    sp[ds] = {"spearman_r0_vs_soh": float(g.soh.corr(g.r0_rel, method="spearman")), "spearman_ocvspan_vs_soh": float(g.soh.corr(g.ocv_span_V, method="spearman")),
              "soh_min": float(g.soh.min()), "soh_median": float(g.soh.median()), "r0_rel_median": float(g.r0_rel.median()), "r0_rel_p95": float(g.r0_rel.quantile(0.95)), "r0_negative_share": float((g.r0_signed_mohm < 0).mean())}
pd.DataFrame(sp).T.to_csv(OUT_DIR / "tier_c_drift_summary.csv")
print("by SoH range (all Tier C datasets):"); print(by.round(3).to_string())
print(); print("by dataset and range:"); print(by_ds.round(3).to_string())
print(); print("all cycles:", allr.round(3).to_dict()); print(); print(pd.DataFrame(sp).T.round(3).to_string())"""),
code("""fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
cols = {"RWTH": "C0", "SDU": "C1", "SNL_LFP": "C2", "UL_Purdue": "C3"}
for ds, g in res[res.soh.notna()].groupby("dataset"):
    axes[0].scatter(g.soh, g.r0_rel, s=6, alpha=0.5, color=cols[ds], label=ds)
    axes[1].scatter(g.soh, g.ocv_span_V, s=6, alpha=0.5, color=cols[ds])
    axes[2].scatter(g.soh, g.twin.clip(lower=0.5), s=6, alpha=0.5, color=cols[ds])
axes[0].set_ylabel("fitted R0 / first fitted R0"); axes[1].set_ylabel("fitted OCV span, first to last knot (V)")
axes[2].set_ylabel("twin score (refitted)"); axes[2].set_yscale("log"); axes[2].axhline(THR_TWIN, color="k", ls="--", lw=0.8)
for ax in axes:
    ax.set_xlabel("SoH (%)"); ax.invert_xaxis(); ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, markerscale=2)
plt.tight_layout(); plt.savefig(OUT_DIR / "tier_c_drift.png", dpi=150); plt.close(); display(Image(OUT_DIR / "tier_c_drift.png"))
(OUT_DIR / "tier_c_report.md").write_text("\\n".join([
    "# Tier C negative control: twin drift and false alarms by SoH range (Notebook 31)", "",
    f"Thresholds (larger of HUST and XJTU validation): twin {THR_TWIN:.1f}, range check {THR_LIM:.1f}. {len(res)} scored cycles of {res.cell.nunique()} cells; {res.soh.notna().sum()} with an SoH value.", "",
    "## False-alarm rate by SoH range", "```", by.round(3).to_string(), "```", "",
    "## By dataset and range", "```", by_ds.round(3).to_string(), "```", "",
    "## Drift summary (Spearman correlation with SoH, R0 relative to first fit)", "```", pd.DataFrame(sp).T.round(3).to_string(), "```", "",
    "All cycles: " + json.dumps({k: round(float(v), 4) for k, v in allr.items()})]))
print("✓ report:", OUT_DIR / "tier_c_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "31_tier_c_drift.ipynb")
print("wrote notebooks/31_tier_c_drift.ipynb")
