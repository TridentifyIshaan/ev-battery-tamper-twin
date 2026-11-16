"""Generate notebooks/37_soh_on_random_walk_cells.ipynb (runs locally on both bundles)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# The SoH Estimator on Random-Walk (Drive-Like) Cells

Almost all cycles of the corpus are constant-current laboratory cycles. XJTU Batch-5 (`XJTU/RW_battery-*`, eight cells) was cycled with a random-walk current, the closest the corpus gets to a drive profile. This notebook asks how the SoH estimator trained on the **constant-current XJTU training cells** performs on these cells, with no retraining:

* model, voltage window and features exactly as in Notebook 13 for XJTU (gradient boosting on the partial voltage-aligned Q(V) window of the training cells);
* target: all labelled cycles of the eight random-walk cells from the consecutive-cycle bundle (capacity over the cell's reference capacity, the label rule of Notebook 13, including the full-discharge rule); because the full-discharge rule may remove most random-walk cycles, the notebook also reports how many cycles pass it;
* reference: the same model on the XJTU test cells of the main bundle (Notebook 13: 0.71 pp RMSE).

The notebook reports the feature coverage (share of window features present) of the random-walk cycles, since a random-walk discharge does not necessarily sweep the voltage window."""),
code("""import sys, os, json, warnings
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
from battery_loader.bundle import load_bundle
from battery_loader.soh_curves import label_cycles, choose_band, curve_features, regression_metrics, make_models
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m2_random_walk"
OUT_DIR.mkdir(parents=True, exist_ok=True)
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
b2 = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
cyc = label_cycles(b); cyc2_all = label_cycles(b2); cyc2_any = label_cycles(b2, full_discharge=False)
rw_all = b2.cycles[b2.cycles.cell.str.startswith("XJTU/RW_")]
rw = cyc2_all[cyc2_all.cell.str.startswith("XJTU/RW_")]; rw_any = cyc2_any[cyc2_any.cell.str.startswith("XJTU/RW_")]
print(f"random-walk cells: {rw_all.cell.nunique()}; cycles {len(rw_all)}; labelled with the full-discharge rule {len(rw)}; without it {len(rw_any)}")"""),
code("""g = cyc[cyc.dataset == "XJTU"]; tr, te = g[g.split == "train"], g[g.split == "test"]
band = choose_band(b, tr.row.to_numpy())
model = make_models()["Gradient boosting"].fit(curve_features(b, tr, band), tr.soh)
ref = regression_metrics(te.soh.to_numpy(), model.predict(curve_features(b, te, band)))
rows = [{"set": "XJTU test cells (constant current), main bundle", "cycles": len(te), "cells": te.cell.nunique(), "rmse": ref["rmse"], "mae": ref["mae"], "r2": ref["r2"], "coverage": np.nan}]
for name, frame in (("random-walk cells, full-discharge rule", rw), ("random-walk cells, all labelled cycles", rw_any)):
    if len(frame) < 5:
        rows.append({"set": name, "cycles": len(frame), "cells": frame.cell.nunique(), "rmse": np.nan, "mae": np.nan, "r2": np.nan, "coverage": np.nan}); continue
    X = curve_features(b2, frame, band)
    cov = float(np.isfinite(X).mean())
    p = model.predict(X); m = regression_metrics(frame.soh.to_numpy(), p)
    rows.append({"set": name, "cycles": len(frame), "cells": frame.cell.nunique(), "rmse": m["rmse"], "mae": m["mae"], "r2": m["r2"], "coverage": cov})
    if name.endswith("rule"):
        keep = frame.assign(pred=p)
res = pd.DataFrame(rows); res.to_csv(OUT_DIR / "random_walk_soh.csv", index=False)
print(res.round(3).to_string(index=False))
if "keep" in dir():
    bycell = keep.groupby("cell").apply(lambda d: pd.Series({"cycles": len(d), "rmse": float(np.sqrt(np.mean((d.pred - d.soh) ** 2))), "bias": float((d.pred - d.soh).mean())}))
    bycell.to_csv(OUT_DIR / "random_walk_soh_by_cell.csv"); print(bycell.round(2).to_string())"""),
code("""fig, ax = plt.subplots(figsize=(5, 5))
if "keep" in dir():
    ax.scatter(keep.soh, keep.pred, s=6, alpha=0.5); lim = [keep.soh.min() - 2, keep.soh.max() + 2]; ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("true SoH (%)"); ax.set_ylabel("estimated SoH (%)"); ax.set_title("Random-walk cells, model from constant-current XJTU cells")
plt.tight_layout(); plt.savefig(OUT_DIR / "random_walk_soh.png", dpi=150); plt.close(); display(Image(OUT_DIR / "random_walk_soh.png"))
(OUT_DIR / "random_walk_soh_report.md").write_text("\\n".join([
    "# SoH estimator on random-walk cells (Notebook 37)", "",
    f"Random-walk cells {rw_all.cell.nunique()}; cycles {len(rw_all)}; labelled with the full-discharge rule {len(rw)}; without it {len(rw_any)}.", "",
    "```", res.round(3).to_string(index=False), "```"]))
print("✓ report")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "37_soh_on_random_walk_cells.ipynb")
print("wrote notebooks/37_soh_on_random_walk_cells.ipynb")
