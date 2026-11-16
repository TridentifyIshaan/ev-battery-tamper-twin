"""Generate notebooks/33_soh_explanation.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Which Voltage Regions Drive the SoH Estimate?

The SoH estimator is the paper's main learned model, but the paper only explained the tamper-diagnosis classifier. This notebook explains the SoH model (histogram gradient boosting on the partial voltage-aligned Q(V) windows of Notebook 13, trained on the training cells of each dataset, explained on its **test** cells):

* **Permutation importance by voltage.** The window features of one voltage point (the charge moved since the window start, Q(V) - Q(V_start), and its increment dQ/dV) are permuted together across test cycles; the importance is the increase in test RMSE (percentage points of SoH). Repeated five times.
* **By segment.** The same for the whole charge window, the whole discharge window and the three scalars (mean temperature, mean charge and discharge current).
* **What changes with ageing.** The mean increment dQ/dV (Ah per V) of discharge cycles with SoH above 95 % and below 85 %, so the voltage regions that carry the importance can be compared with where the curves actually change.

The link to degradation modes in the paper is an interpretation of these plots, not a measurement: this analysis does not separate loss of lithium inventory from loss of active material."""),
code("""import sys, os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore")
repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle, V_GRID, DATASET_CHEMISTRY
from battery_loader.soh_curves import label_cycles, choose_band, curve_features, regression_metrics, make_models
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m2_explain"
OUT_DIR.mkdir(parents=True, exist_ok=True)
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
cyc = label_cycles(b)
DATASETS = ["Stanford", "HUST", "XJTU", "Farasis"]
N_REP = 5
print(cyc[cyc.dataset.isin(DATASETS)].groupby(["dataset", "split"]).cell.nunique().unstack().fillna(0).astype(int).to_string())"""),
code("""def column_map(band, grid):
    \"\"\"(segment, voltage) of every column of curve_features (charge window, discharge window, scalars).\"\"\"
    cols = []
    for seg, mask in (("charge", band.chg), ("discharge", band.dis)):
        if mask.sum() >= 2:
            v = grid[np.flatnonzero(mask)][1:]
            cols += [(seg, float(x), "Q") for x in v] + [(seg, float(x), "dQ/dV") for x in v]
    cols += [("scalar", np.nan, n) for n in ("temperature", "charge current", "discharge current")]
    return cols
def perm_importance(model, X, y, groups, rng, n_rep=N_REP):
    base = np.sqrt(np.mean((model.predict(X) - y) ** 2)); out = []
    for ix in groups:
        d = []
        for _ in range(n_rep):
            Xp = X.copy(); Xp[:, ix] = X[rng.permutation(len(X))][:, ix]
            d.append(np.sqrt(np.mean((model.predict(Xp) - y) ** 2)) - base)
        out.append(float(np.mean(d)))
    return base, np.array(out)
res, seg_rows, curves = [], [], {}
for ds in DATASETS:
    g = cyc[cyc.dataset == ds]; tr, te = g[g.split == "train"], g[g.split == "test"]
    band = choose_band(b, tr.row.to_numpy()); grid = V_GRID[DATASET_CHEMISTRY[ds]]
    Xtr, Xte = curve_features(b, tr, band), curve_features(b, te, band)
    model = make_models()["Gradient boosting"].fit(Xtr, tr.soh)
    cm = column_map(band, grid); rng = np.random.default_rng(0)
    keyed = {}
    for j, (seg, v, kind) in enumerate(cm):
        keyed.setdefault((seg, v), []).append(j)
    keys = list(keyed); base, imp = perm_importance(model, Xte, te.soh.to_numpy(), [keyed[k] for k in keys], rng)
    for (seg, v), val in zip(keys, imp):
        res.append({"dataset": ds, "segment": seg, "voltage_V": v, "importance_pp": val})
    segs = {}
    for j, (seg, v, kind) in enumerate(cm):
        segs.setdefault(seg, []).append(j)
    _, simp = perm_importance(model, Xte, te.soh.to_numpy(), list(segs.values()), rng)
    for seg, val in zip(segs, simp):
        seg_rows.append({"dataset": ds, "segment": seg, "importance_pp": val})
    # mean dQ/dV of discharge cycles at high and low SoH
    dm = band.dis
    if dm.sum() >= 2:
        q = b.dis[g.row.to_numpy()][:, dm].astype(float); q = q - q[:, :1]; v = grid[np.flatnonzero(dm)]
        dq = np.diff(q, axis=1) / np.diff(v)[None, :]
        hi, lo = g.soh.to_numpy() > 95, g.soh.to_numpy() < 85
        curves[ds] = (v[1:], np.nanmean(dq[hi], axis=0), np.nanmean(dq[lo], axis=0) if lo.sum() > 5 else None)
    print(f"{ds}: test RMSE {base:.2f} pp; {len(te)} cycles; window {band.chg.sum()} charge + {band.dis.sum()} discharge points")
imp_v = pd.DataFrame(res); imp_s = pd.DataFrame(seg_rows)
imp_v.to_csv(OUT_DIR / "soh_importance_by_voltage.csv", index=False); imp_s.to_csv(OUT_DIR / "soh_importance_by_segment.csv", index=False)
print(imp_s.round(2).to_string(index=False))"""),
code("""summary = []
for ds in DATASETS:
    for seg in ("charge", "discharge"):
        g = imp_v[(imp_v.dataset == ds) & (imp_v.segment == seg)].dropna()
        if g.empty:
            continue
        g = g.sort_values("voltage_V"); tot = g.importance_pp.clip(lower=0).sum()
        third = np.array_split(g.importance_pp.clip(lower=0).to_numpy(), 3)
        summary.append({"dataset": ds, "segment": seg, "peak_voltage_V": float(g.voltage_V.iloc[g.importance_pp.argmax()]),
                        "peak_importance_pp": float(g.importance_pp.max()), "window_V": f"{g.voltage_V.min():.2f} to {g.voltage_V.max():.2f}",
                        "share_low_third": float(third[0].sum() / tot) if tot > 0 else np.nan, "share_mid_third": float(third[1].sum() / tot) if tot > 0 else np.nan,
                        "share_high_third": float(third[2].sum() / tot) if tot > 0 else np.nan})
summary = pd.DataFrame(summary); summary.to_csv(OUT_DIR / "soh_importance_summary.csv", index=False)
print(summary.round(3).to_string(index=False))
fig, axes = plt.subplots(2, len(DATASETS), figsize=(4.2 * len(DATASETS), 7), squeeze=False)
for k, ds in enumerate(DATASETS):
    for seg, c in (("charge", "C0"), ("discharge", "C1")):
        g = imp_v[(imp_v.dataset == ds) & (imp_v.segment == seg)].dropna().sort_values("voltage_V")
        if len(g):
            axes[0, k].plot(g.voltage_V, g.importance_pp, c + "-o", ms=3, label=seg)
    axes[0, k].set_title(ds); axes[0, k].set_xlabel("voltage (V)"); axes[0, k].grid(alpha=0.3)
    if ds in curves:
        v, hi, lo = curves[ds]
        axes[1, k].plot(v, hi, "C2", label="SoH > 95 %")
        if lo is not None:
            axes[1, k].plot(v, lo, "C3", label="SoH < 85 %")
        axes[1, k].legend(fontsize=7)
    axes[1, k].set_xlabel("voltage (V)"); axes[1, k].grid(alpha=0.3)
axes[0, 0].set_ylabel("permutation importance (pp RMSE)"); axes[0, 0].legend(fontsize=7); axes[1, 0].set_ylabel("discharge dQ/dV (Ah/V)")
plt.tight_layout(); plt.savefig(OUT_DIR / "soh_importance.png", dpi=150); plt.close(); display(Image(OUT_DIR / "soh_importance.png"))
(OUT_DIR / "soh_explain_report.md").write_text("\\n".join([
    "# Which voltage regions drive the SoH estimate (Notebook 33)", "",
    "Permutation importance (increase of test RMSE in percentage points) of the Q(V) window features of the gradient-boosting SoH model, grouped by voltage.", "",
    "## By segment", "```", imp_s.round(2).to_string(index=False), "```", "",
    "## By voltage: peak and thirds of the window", "```", summary.round(3).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "soh_explain_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "33_soh_explanation.ipynb")
print("wrote notebooks/33_soh_explanation.ipynb")
