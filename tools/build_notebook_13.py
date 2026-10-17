"""Generate notebooks/13_m2_soh_from_aligned_curves.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# M2 v2: SOH from Voltage-Aligned Partial Charge/Discharge Curves (real data)

**Data.** The real-data bundle exported by Notebook 12 from the Kaggle corpus: every cycle of the Tier V cells (Stanford, HUST, XJTU, Farasis) with its charge and discharge capacity-vs-voltage curve Q(V) on a fixed per-chemistry voltage grid. The cell split is Notebook 05's (206 train / 44 validation / 44 test cells, seed 42).

**Label.** SOH = cycle discharge capacity / the cell's reference capacity (median of complete cycles 2–11). Only cycles whose discharge reaches the dataset's deep-discharge voltage are labelled (partial discharges under-measure capacity); the limit comes from training cells.

**Input.** A *partial* voltage window per dataset: grid points covered by ≥ 90 % of the training cells' complete cycles, with the outer 20 % trimmed at both ends so the window never reaches the charge-start or discharge cut-off voltage. Charge moved is measured from the window's first voltage, so the input never contains the cycle's full capacity (which is the label). Features: the relative Q(V) curve, its increments (incremental capacity), mean temperature and mean currents.

**Protocol.** Models and windows are chosen on training/validation cells only. Test cells are scored once, at the end. Confidence intervals resample whole cells."""),
code("""import sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.soh_curves import (label_cycles, choose_band, curve_features, regression_metrics,
                                       bootstrap_ci, make_models, drop_constant, ica_features,
                                       curve_tensor, train_cnn)
import os
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))   # override only for dry runs
OUT_DIR = Path(os.environ.get("REAL_OUT", repo_root / "outputs")) / "m2_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
b = load_bundle(BUNDLE)
cyc = label_cycles(b)
print(f"✓ Bundle v{b.manifest['version']}: {b.cycles.cell.nunique()} cells, {len(b.cycles):,} cycles; "
      f"{len(cyc):,} complete cycles with labels in 50-110 %")
print(cyc.groupby(["dataset", "split"]).cell.nunique().unstack().fillna(0).astype(int).to_string())"""),
md("## 1. Model selection on validation cells (per dataset)"),
code("""DATASETS = ["Stanford", "HUST", "XJTU", "Farasis"]
selection, fitted = [], {}
for ds in DATASETS:
    g = cyc[(cyc.dataset == ds) & (cyc.split != "control")]
    tr, va = g[g.split == "train"], g[g.split == "val"]
    band = choose_band(b, tr.row.to_numpy())
    if band.size < 4 or len(tr) == 0 or len(va) == 0:
        print(f"{ds}: no usable voltage window"); continue
    Xtr, Xva = drop_constant(curve_features(b, tr, band), curve_features(b, va, band))
    for name, model in make_models().items():
        t0 = time.time()
        model.fit(Xtr, tr.soh)
        r = regression_metrics(va.soh.to_numpy(), model.predict(Xva))
        selection.append({"dataset": ds, "model": name, "val_rmse": r["rmse"], "val_mae": r["mae"], "val_r2": r["r2"],
                          "window_pts": f"{band.chg.sum()} chg + {band.dis.sum()} dis", "fit_s": round(time.time() - t0, 1)})
        fitted[(ds, name)] = (model, band)
    # published-style deep model: 1D CNN on the same partial curves (early stopping on validation)
    t0 = time.time()
    cnn_pred, cnn_val = train_cnn(curve_tensor(b, tr, band), tr.soh.to_numpy(np.float32),
                                  curve_tensor(b, va, band), va.soh.to_numpy())
    rc = regression_metrics(va.soh.to_numpy(), cnn_pred(curve_tensor(b, va, band)))
    selection.append({"dataset": ds, "model": "1D CNN (deep)", "val_rmse": rc["rmse"], "val_mae": rc["mae"], "val_r2": rc["r2"],
                      "window_pts": f"{band.chg.sum()} chg + {band.dis.sum()} dis", "fit_s": round(time.time() - t0, 1)})
    fitted[(ds, "1D CNN (deep)")] = (cnn_pred, band)
sel = pd.DataFrame(selection)
best = sel.loc[sel.groupby("dataset").val_rmse.idxmin()].set_index("dataset")
print(sel.round(3).to_string(index=False))
print("\\nSelected (lowest validation RMSE):", best.model.to_dict())"""),
md("""## 2. Held-out test cells

The test cells were first scored with an earlier version of this notebook (all complete cycles labelled, no seeds or ICA baseline). This version adds the full-discharge label rule, a published-style ICA baseline and repeated seeds; all three were decided on training/validation cells. Reported test numbers are from this version."""),
code("""rows, preds = [], []
for ds, rec in best.iterrows():
    model, band = fitted[(ds, rec.model)]
    g = cyc[cyc.dataset == ds]
    tr, te = g[g.split == "train"], g[g.split == "test"]
    if len(te) == 0:
        continue
    Xtr, Xte = drop_constant(curve_features(b, tr, band), curve_features(b, te, band))
    cnn_pred, _ = fitted[(ds, "1D CNN (deep)")]
    p_cnn = cnn_pred(curve_tensor(b, te, band))
    p = p_cnn if rec.model == "1D CNN (deep)" else model.predict(Xte)
    y = te.soh.to_numpy()
    r = regression_metrics(y, p)
    lo, hi = bootstrap_ci(y, p, te.cell.to_numpy(), "rmse")
    # repeated seeds (gradient boosting uses a random internal early-stopping split)
    seed_rmse = []
    va_ = g[g.split == "val"]
    for seed in range(5):
        if rec.model == "1D CNN (deep)":
            ps, _ = train_cnn(curve_tensor(b, tr, band), tr.soh.to_numpy(np.float32),
                              curve_tensor(b, va_, band), va_.soh.to_numpy(), seed=seed)
            seed_rmse.append(regression_metrics(y, ps(curve_tensor(b, te, band)))["rmse"])
        else:
            ms = make_models(seed)[rec.model].fit(Xtr, tr.soh)
            seed_rmse.append(regression_metrics(y, ms.predict(Xte))["rmse"])
    # ICA baseline (dQ/dV peak height and position, charge moved), ridge regression, same windows and cells
    Itr, Ite = drop_constant(ica_features(b, tr, band), ica_features(b, te, band))
    ica = make_models()["Ridge (linear)"].fit(Itr, tr.soh)
    r_ica = regression_metrics(y, ica.predict(Ite))
    rows.append({"dataset": ds, "model": rec.model, "test_cells": te.cell.nunique(), "test_cycles": len(te),
                 "rmse": r["rmse"], "rmse_ci95": f"{lo:.2f}-{hi:.2f}", "rmse_5seeds": f"{np.mean(seed_rmse):.2f} ± {np.std(seed_rmse):.2f}",
                 "mae": r["mae"], "r2": r["r2"], "ICA_baseline_rmse": r_ica["rmse"], "ICA_baseline_r2": r_ica["r2"],
                 "CNN_rmse": regression_metrics(y, p_cnn)["rmse"], "CNN_r2": regression_metrics(y, p_cnn)["r2"]})
    preds.append(te.assign(soh_pred=p)[["cell", "dataset", "cycle", "soh", "soh_pred"]])
test_df = pd.DataFrame(rows)
pred_df = pd.concat(preds, ignore_index=True)
all_m = regression_metrics(pred_df.soh.to_numpy(), pred_df.soh_pred.to_numpy())
lo, hi = bootstrap_ci(pred_df.soh.to_numpy(), pred_df.soh_pred.to_numpy(), pred_df.cell.to_numpy(), "rmse")
print(test_df.round(3).to_string(index=False))
print(f"\\nAll test cells: RMSE {all_m['rmse']:.2f} % (95 % CI {lo:.2f}-{hi:.2f}), MAE {all_m['mae']:.2f} %, "
      f"R² {all_m['r2']:.3f}, {pred_df.cell.nunique()} cells, {len(pred_df):,} cycles")
pred_df.to_parquet(OUT_DIR / "m2_v2_test_predictions.parquet", index=False)"""),
md("""## 2b. Cross-dataset transfer

Train on the training cells of one dataset and test on the test cells of another of the same chemistry, using the source dataset's voltage window and gradient boosting. This measures how far a model generalises to cells from a different lab, test protocol and cell batch."""),
code("""pairs = [("Stanford", "HUST"), ("HUST", "Stanford"), ("XJTU", "Farasis"), ("Farasis", "XJTU")]
xrows = []
for src_ds, dst_ds in pairs:
    s_tr = cyc[(cyc.dataset == src_ds) & (cyc.split == "train")]
    d_te = cyc[(cyc.dataset == dst_ds) & (cyc.split == "test")]
    if len(s_tr) == 0 or len(d_te) == 0:
        continue
    band = choose_band(b, s_tr.row.to_numpy())
    Xs, Xd = curve_features(b, s_tr, band), curve_features(b, d_te, band)
    keep = np.isfinite(Xs).any(0) & (np.nanstd(Xs, axis=0) > 1e-12)
    m = make_models()["Gradient boosting"].fit(Xs[:, keep], s_tr.soh)
    pd_ = m.predict(Xd[:, keep])
    coverage = float(np.isfinite(Xd[:, keep]).mean())
    r = regression_metrics(d_te.soh.to_numpy(), pd_)
    in_ds = test_df.set_index("dataset").rmse.get(dst_ds, np.nan)
    xrows.append({"train on": src_ds, "test on": dst_ds, "rmse": r["rmse"], "mae": r["mae"], "r2": r["r2"],
                  "in-dataset rmse": in_ds, "feature coverage on target": round(coverage, 3)})
xfer = pd.DataFrame(xrows)
print(xfer.round(3).to_string(index=False))
xfer.to_csv(OUT_DIR / "m2_v2_cross_dataset.csv", index=False)"""),
md("""## 3. Ablation: what if the window included the full curve?

Using the full covered voltage range (no trimming, absolute charge) lets the curve reach the cut-off voltage, where it contains the cycle's capacity itself. This is shown only to quantify how much such a setup would overstate accuracy; it is **not** the reported model."""),
code("""abl = []
for ds in best.index:
    g = cyc[cyc.dataset == ds]
    tr, va = g[g.split == "train"], g[g.split == "val"]
    full = choose_band(b, tr.row.to_numpy(), trim=0.0)
    def absolute(frame, band):
        r = frame.row.to_numpy()
        parts = [b.chg[r][:, band.chg], b.dis[r][:, band.dis], frame[["temp_mean_C", "i_chg_mean_A", "i_dis_mean_A"]].to_numpy()]
        return np.hstack([p for p in parts if p.shape[1]]).astype(float)
    Xtr, Xva = drop_constant(absolute(tr, full), absolute(va, full))
    abl_model = best.loc[ds, "model"] if best.loc[ds, "model"] in make_models() else "Gradient boosting"
    m = make_models()[abl_model].fit(Xtr, tr.soh)
    r = regression_metrics(va.soh.to_numpy(), m.predict(Xva))
    ref_rmse = sel[(sel.dataset == ds) & (sel.model == abl_model)].val_rmse.iloc[0]
    abl.append({"dataset": ds, "model": abl_model, "partial window (reported) val RMSE": ref_rmse,
                "full curve (leaks capacity) val RMSE": r["rmse"]})
print(pd.DataFrame(abl).round(3).to_string(index=False))"""),
md("## 4. Figures"),
code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
for ds, g in pred_df.groupby("dataset"):
    ax.scatter(g.soh, g.soh_pred, s=3, alpha=0.25, label=ds)
lim = [pred_df.soh.min() - 2, pred_df.soh.max() + 2]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("True SOH (%)"); ax.set_ylabel("Predicted SOH (%)")
ax.set_title(f"Held-out test cells: RMSE {all_m['rmse']:.2f} %, R² {all_m['r2']:.3f}")
ax.legend(markerscale=4); ax.grid(alpha=0.3)
ax = axes[1]
for ds in pred_df.dataset.unique():
    cell = pred_df[pred_df.dataset == ds].cell.iloc[0]
    g = pred_df[pred_df.cell == cell].sort_values("cycle")
    line, = ax.plot(g.cycle, g.soh, lw=1.5, label=f"{cell} true")
    ax.plot(g.cycle, g.soh_pred, ".", ms=2, color=line.get_color(), alpha=0.5)
ax.set_xlabel("Cycle"); ax.set_ylabel("SOH (%)"); ax.set_title("One test cell per dataset: true (line) vs predicted (dots)")
ax.legend(fontsize=7); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "m2_v2_test_results.png", dpi=150)
plt.close()
print("✓ Figure:", OUT_DIR / "m2_v2_test_results.png")"""),
code("""report = ["# M2 v2: SOH from voltage-aligned partial curves (real data)", "",
          f"Bundle v{b.manifest['version']}; Notebook 05 cell split; test cells scored once.", "",
          "## Model selection (validation)", "```", sel.round(3).to_string(index=False), "```", "",
          "## Test results", "```", test_df.round(3).to_string(index=False), "```", "",
          f"All test cells: RMSE {all_m['rmse']:.2f} % (95 % CI {lo:.2f}-{hi:.2f}), MAE {all_m['mae']:.2f} %, R² {all_m['r2']:.3f}.", "",
          "## Cross-dataset transfer (train on one dataset, test on another)", "```", xfer.round(3).to_string(index=False), "```", "",
          "## Ablation (validation)", "```", pd.DataFrame(abl).round(3).to_string(index=False), "```"]
(OUT_DIR / "m2_v2_report.md").write_text("\\n".join(report))
test_df.to_csv(OUT_DIR / "m2_v2_test_metrics.csv", index=False)
print("✓ Report:", OUT_DIR / "m2_v2_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "13_m2_soh_from_aligned_curves.ipynb")
print("wrote notebooks/13_m2_soh_from_aligned_curves.ipynb")
