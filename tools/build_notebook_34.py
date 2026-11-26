"""Generate notebooks/34_few_shot_transfer.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# How Much Target Data Fixes Cross-Laboratory Transfer?

Notebook 13 showed that an SoH model trained on one laboratory's cells fails on another's (10 to 29 % RMSE between datasets of the same chemistry). This notebook asks how much target data brings the error down:

* **Pooled few-shot.** Gradient boosting trained on the source dataset's training cells **plus k training cells of the target dataset** (k = 0, 1, 2, 4, 8, 16), tested on the target's test cells. Features use the **target** dataset's voltage window (what a deployment on the target would use); source features outside that window are missing and imputed by the median, as in the model pipeline. **Ten random draws** of the k target cells per k (faculty review of Draft 11, comment 14), reported as mean ± standard deviation with the range; when k reaches the number of target training cells every draw is the same, so it is run once.
* **Target only.** The same k target cells alone, no source data.
* **Early cycles.** Source cells plus the first n labelled cycles of **every** target training cell (n = 5, 10, 25, 50), to see whether early life alone is enough.

The target's own full training set is the in-dataset reference from Notebook 13. The smallest k (or n) that brings the mean RMSE below 2 percentage points is reported where it exists."""),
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
from battery_loader.bundle import load_bundle
from battery_loader.soh_curves import label_cycles, choose_band, curve_features, regression_metrics, make_models
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m2_few_shot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
cyc = label_cycles(b)
PAIRS = [("Stanford", "HUST"), ("HUST", "Stanford"), ("XJTU", "Farasis"), ("Farasis", "XJTU")]
KS, DRAWS, NS = (0, 1, 2, 4, 8, 16), 10, (5, 10, 25, 50)
ref = pd.read_csv(OUTPUTS / "m2_v2" / "m2_v2_cross_dataset.csv").set_index(["train on", "test on"])
def fit_eval(Xs, ys, Xt, yt):
    m = make_models()["Gradient boosting"].fit(Xs, ys)
    return regression_metrics(yt, m.predict(Xt))["rmse"]
rows, t0 = [], time.time()
for src, dst in PAIRS:
    s_tr = cyc[(cyc.dataset == src) & (cyc.split == "train")]
    d_tr = cyc[(cyc.dataset == dst) & (cyc.split == "train")]
    d_te = cyc[(cyc.dataset == dst) & (cyc.split == "test")]
    band = choose_band(b, d_tr.row.to_numpy())
    Xs, Xtr, Xte = curve_features(b, s_tr, band), curve_features(b, d_tr, band), curve_features(b, d_te, band)
    cells_d = sorted(d_tr.cell.unique()); yt = d_te.soh.to_numpy()
    print(f"{src} -> {dst}: {len(s_tr)} source cycles, {len(cells_d)} target training cells, {len(d_te)} target test cycles, "
          f"source feature coverage under the target window {np.isfinite(Xs).mean():.2f}")
    for k in KS:
        for draw in range(DRAWS if 0 < k < len(cells_d) else 1):
            pick = np.random.default_rng([k, draw]).choice(cells_d, min(k, len(cells_d)), replace=False) if k else []
            msk = d_tr.cell.isin(pick).to_numpy()
            Xp = np.vstack([Xs, Xtr[msk]]); yp = np.concatenate([s_tr.soh.to_numpy(), d_tr.soh.to_numpy()[msk]])
            rows.append({"pair": f"{src} to {dst}", "mode": "pooled", "k_cells": k, "n_cycles": 0, "draw": draw, "rmse": fit_eval(Xp, yp, Xte, yt)})
            if k:
                rows.append({"pair": f"{src} to {dst}", "mode": "target only", "k_cells": k, "n_cycles": 0, "draw": draw,
                             "rmse": fit_eval(Xtr[msk], d_tr.soh.to_numpy()[msk], Xte, yt)})
    for n in NS:
        d_early = d_tr.sort_values(["cell", "cycle"]).groupby("cell").head(n)
        msk = d_tr.index.isin(d_early.index)
        Xp = np.vstack([Xs, Xtr[msk]]); yp = np.concatenate([s_tr.soh.to_numpy(), d_tr.soh.to_numpy()[msk]])
        rows.append({"pair": f"{src} to {dst}", "mode": "pooled, early cycles", "k_cells": len(cells_d), "n_cycles": n, "draw": 0, "rmse": fit_eval(Xp, yp, Xte, yt)})
    print(f"  done ({time.time() - t0:.0f} s)")
res = pd.DataFrame(rows); res.to_csv(OUT_DIR / "few_shot_runs.csv", index=False)
summ = res.groupby(["pair", "mode", "k_cells", "n_cycles"]).rmse.agg(["mean", "std", "min", "max", "count"]).reset_index()
summ["in_dataset_rmse"] = summ.pair.map(lambda p: ref.loc[tuple(p.split(" to ")), "in-dataset rmse"])
summ.to_csv(OUT_DIR / "few_shot_summary.csv", index=False)
print(summ.round(2).to_string(index=False))"""),
code("""smallest = []
for pair, g in summ.groupby("pair"):
    for mode in ("pooled", "target only"):
        h = g[(g["mode"] == mode) & (g.k_cells > 0)].sort_values("k_cells"); ok = h[h["mean"] < 2.0]
        smallest.append({"pair": pair, "mode": mode, "smallest_k_below_2pp": float(ok.k_cells.min()) if len(ok) else np.nan,
                         "best_mean_rmse": float(h["mean"].min()), "k_at_best": float(h.k_cells.iloc[h["mean"].argmin()])})
    h = g[g["mode"] == "pooled, early cycles"].sort_values("n_cycles"); ok = h[h["mean"] < 2.0]
    smallest.append({"pair": pair, "mode": "pooled, early cycles", "smallest_k_below_2pp": float(ok.n_cycles.min()) if len(ok) else np.nan,
                     "best_mean_rmse": float(h["mean"].min()), "k_at_best": float(h.n_cycles.iloc[h["mean"].argmin()])})
smallest = pd.DataFrame(smallest); smallest.to_csv(OUT_DIR / "few_shot_smallest.csv", index=False)
print(smallest.round(2).to_string(index=False))
fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=False)
for ax, (src, dst) in zip(axes, PAIRS):
    p = f"{src} to {dst}"
    for mode, c in (("pooled", "C0"), ("target only", "C1")):
        g = summ[(summ.pair == p) & (summ["mode"] == mode)].sort_values("k_cells")
        ax.errorbar(g.k_cells.clip(lower=0.7), g["mean"], g["std"].fillna(0), fmt=c + "-o", ms=4, label=mode, capsize=2)
    ax.axhline(2.0, color="0.5", ls=":"); ax.axhline(summ[summ.pair == p].in_dataset_rmse.iloc[0], color="C2", ls="--", lw=0.8, label="in-dataset")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(p); ax.set_xlabel("target training cells k (0 shown at 0.7)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("target test RMSE (pp)"); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "few_shot.png", dpi=150); plt.close(); display(Image(OUT_DIR / "few_shot.png"))
(OUT_DIR / "few_shot_report.md").write_text("\\n".join([
    "# Few-shot transfer across laboratories (Notebook 34)", "",
    "Gradient boosting; the target dataset's voltage window; mean ± std (min, max) over ten random draws of the k target training cells.", "",
    "```", summ.round(2).to_string(index=False), "```", "", "## Smallest k (or n early cycles) below 2 pp, and the best result", "```",
    smallest.round(2).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "few_shot_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "34_few_shot_transfer.ipynb")
print("wrote notebooks/34_few_shot_transfer.ipynb")
