"""Generate notebooks/18_paper_figures.ipynb (runs locally on the real-data bundle and saved outputs)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Paper figures not produced by Notebooks 13 to 17

Three figures used in the research paper that the module notebooks do not draw:

1. **Voltage-aligned discharge curves Q(V)** of one HUST (LFP) and one XJTU (NMC) test cell, coloured by SOH (from the real-data bundle);
2. **SOH test RMSE** of the selected model against the ICA baseline and the 1D CNN (from `outputs/m2_v2/m2_v2_test_metrics.csv`);
3. **Multi-cycle detection** on HUST test runs for N = 1, 3, 5 cycles (from `outputs/m3_v2/m3_v2_multicycle.csv`).

Nothing is re-trained here; every number is read from the bundle or from the saved outputs of Notebooks 13 and 14. Figures are written to `outputs/paper_figures/`."""),
code("""import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
OUTPUTS = repo_root / "outputs"
OUT_DIR = OUTPUTS / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("✓ bundle:", BUNDLE)"""),
md("""## 1. Voltage-aligned discharge curves

Each complete cycle's discharge curve is stored on a fixed 64-point voltage grid per chemistry (`curves.npz`). SOH is the cycle's capacity over the median of complete cycles 2 to 11, as in Notebook 13. Fourteen cycles spread over each cell's life are drawn."""),
code("""cyc = pd.read_parquet(BUNDLE / "cycles.parquet", columns=["cell", "cycle", "capacity", "complete"])
curves = np.load(BUNDLE / "curves.npz")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, cell, grid, chem in ((axes[0], "HUST/10-4", "v_grid_lfp", "LFP"), (axes[1], "XJTU/3C_battery-3", "v_grid_nmc", "NMC")):
    idx = np.flatnonzero((cyc["cell"] == cell).to_numpy() & cyc["complete"].to_numpy())
    cap = cyc["capacity"].to_numpy()[idx]
    ref = np.median(cap[1:11])
    soh = 100 * cap / ref
    norm = matplotlib.colors.Normalize(soh.min(), min(soh.max(), 102))
    for k in idx[np.linspace(0, len(idx) - 1, 14).astype(int)]:
        q = curves["dis"][k]
        ok = np.isfinite(q)
        ax.plot(q[ok], curves[grid][ok], color=plt.cm.viridis(norm(100 * cyc["capacity"].iat[k] / ref)))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="SOH (%)")
    ax.set_xlabel("discharged charge Q (Ah)"); ax.set_ylabel("V"); ax.set_title(f"{cell} ({chem}): Q(V) discharge curves")
    ax.grid(alpha=0.3)
# The paper uses qv_curves.png from tools/paper_plots_extra.py (plain labels); this copy keeps its own name.
plt.tight_layout(); plt.savefig(OUT_DIR / "qv_curves_nb18.png", dpi=150); plt.close()
display(Image(OUT_DIR / "qv_curves_nb18.png"))"""),
md("""## 2. SOH test RMSE against the baselines"""),
code("""m = pd.read_csv(OUTPUTS / "m2_v2" / "m2_v2_test_metrics.csv").set_index("dataset").loc[["Stanford", "HUST", "XJTU", "Farasis"]]
x = np.arange(len(m))
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - 0.27, m["ICA_baseline_rmse"], 0.27, label="ICA baseline")
ax.bar(x, m["CNN_rmse"], 0.27, label="1D CNN")
ax.bar(x + 0.27, m["rmse"], 0.27, label="selected model")
for xi, v in zip(x, m["rmse"]):
    ax.text(xi + 0.27, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x, m.index); ax.set_ylabel("test RMSE (% SOH)"); ax.set_title("SOH on held-out test cells: selected model vs baselines")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "soh_rmse_vs_baselines.png", dpi=150); plt.close()
display(Image(OUT_DIR / "soh_rmse_vs_baselines.png"))
m[["model", "rmse", "ICA_baseline_rmse", "CNN_rmse"]].round(2)"""),
md("""## 3. Multi-cycle detection on HUST test runs"""),
code("""d = pd.read_csv(OUTPUTS / "m3_v2" / "m3_v2_multicycle.csv")
d = d[d.dataset == "HUST"]
cases = [("clean", 0.0, "clean"), ("voltage_bias_mV", 25.0, "V bias 25 mV"), ("voltage_drift_mV", 50.0, "V drift 50 mV"),
         ("current_gain_pct", 5.0, "I gain 5 %"), ("current_offset_pct", 2.0, "I offset 2 %"), ("coordinated_pct", 5.0, "coordinated 5 %")]
x = np.arange(len(cases))
fig, ax = plt.subplots(figsize=(10, 4))
for j, n in enumerate((1, 3, 5)):
    vals = [100 * d[(d.attack == a) & (d.magnitude == mg) & (d.N == n)].rate.iat[0] for a, mg, _ in cases]
    ax.bar(x + (j - 1) * 0.27, vals, 0.27, label=f"N = {n} cycles")
ax.set_xticks(x, [c[2] for c in cases]); ax.set_ylabel("runs flagged (%)"); ax.set_ylim(0, 100)
ax.set_title("HUST test runs flagged with evidence accumulated over N cycles"); ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "multicycle_detection.png", dpi=150); plt.close()
display(Image(OUT_DIR / "multicycle_detection.png"))
print("✓ figures in", OUT_DIR)"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "18_paper_figures.ipynb")
print("wrote notebooks/18_paper_figures.ipynb")
