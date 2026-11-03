"""Generate notebooks/22_twin_near_cutoff.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# A Twin That Bends Near the Cut-Off Voltages

On XJTU cells the linear twin misses the sharp end-of-discharge knee and the rest after it by hundreds of millivolts on a minority of rows. Those spikes inflate the clean scores, so the alarm threshold is high and small attacks are lost below it.

Two remedies, chosen on validation cells:

* **edge knots**: extra OCV knots inside each end of the charge range, so that OCV(q) can bend sharply near the cut-off voltages (the twin stays linear in its parameters);
* **voltage-edge mask**: rows whose clean measured voltage lies within a share of the history voltage range from either extreme are left out of the score (the mask is computed from the clean cycle, so an attack cannot move it).

The score is the onset-free twin score of Notebook 19 (reference from the history cycles, whole cycle scored). Each variant is scored on validation cells; the one with the highest mean AUC over HUST and XJTU is scored once on the test cells and on the Tier C cells. The EKF, ARX and range-check baselines do not use the twin's knots and are unchanged from Notebook 19."""),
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
from battery_loader.detect import evaluate_cell_blind, roc_auc, threshold_at_fpr, ONSET_MODES
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m1_cutoff"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 15))
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
BASE_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
def cells(split, datasets=("HUST", "XJTU")):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed
            and (datasets is None or c.split("/")[0] in datasets) and c in STREAM_CELLS]
def run(cell_list, kw, edge_frac, **extra):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_blind)(groups[c], c, twin_kw={**BASE_KW, **kw},
                                                                 max_eval_cycles=MAX_EVAL, ekf=False,
                                                                 edge_frac=edge_frac, **extra) for c in cell_list)
    df = pd.DataFrame([r for p in parts for r in p])
    df["twin"] = df["twin_none"]
    return df
def mean_auc(df):
    out = {}
    for ds, g in df.groupby("dataset"):
        cl = g[g["mode"] == "clean"]
        out[ds] = float(np.mean([roc_auc(cl.twin, gg.twin) for _, gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"])]))
    return out"""),
md("## 1. Validation: choose the twin variant"),
code("""VARIANTS = {
    "current twin": ({}, 0.0),
    "mask 5%": ({}, 0.05), "mask 10%": ({}, 0.10), "mask 20%": ({}, 0.20),
    "40 even knots": ({"n_knots": 40}, 0.0),
    "4 edge knots": ({"edge_knots": 4}, 0.0), "8 edge knots": ({"edge_knots": 8}, 0.0),
    "4 edge knots + mask 5%": ({"edge_knots": 4}, 0.05), "4 edge knots + mask 10%": ({"edge_knots": 4}, 0.10),
    "8 edge knots + mask 5%": ({"edge_knots": 8}, 0.05), "8 edge knots + mask 10%": ({"edge_knots": 8}, 0.10),
    "8 edge knots + mask 20%": ({"edge_knots": 8}, 0.20), "12 edge knots + mask 10%": ({"edge_knots": 12}, 0.10),
    "8 edge knots (outer 5%) + mask 10%": ({"edge_knots": 8, "edge_width": 0.05}, 0.10),
    "8 edge knots (outer 20%) + mask 10%": ({"edge_knots": 8, "edge_width": 0.2}, 0.10),
}
rows = []
for name, (kw, ef) in VARIANTS.items():
    a = mean_auc(run(cells("val"), kw, ef, modes=("fixed30", "start", "random")))
    rows.append({"variant": name, **a, "mean": float(np.mean(list(a.values())))})
sweep = pd.DataFrame(rows).sort_values("mean", ascending=False)
sweep.to_csv(OUT_DIR / "cutoff_validation_sweep.csv", index=False)
CHOSEN = sweep.iloc[0].variant
KW, EDGE = VARIANTS[CHOSEN]
(OUT_DIR / "cutoff_config.json").write_text(json.dumps({"variant": CHOSEN, "twin_kw": {**BASE_KW, **KW}, "edge_frac": EDGE}))
print(sweep.round(3).to_string(index=False))
print("chosen:", CHOSEN)"""),
md("## 2. Thresholds and held-out test cells (scored once)"),
code("""results = {}
for label, (kw, ef) in {"current twin": VARIANTS["current twin"], "chosen twin": (KW, EDGE)}.items():
    val = run(cells("val"), kw, ef)
    thr = {ds: threshold_at_fpr(g[g["mode"] == "clean"].twin, 0.01) for ds, g in val.groupby("dataset")}
    test = run(cells("test"), kw, ef)
    ctrl = run(cells("control", None), kw, ef, attacks={}, modes=())
    results[label] = (thr, test, ctrl)
    print(label, {k: round(v, 1) for k, v in thr.items()})
rows = []
for label, (thr, test, ctrl) in results.items():
    for ds, g in test.groupby("dataset"):
        cl = g[g["mode"] == "clean"]
        rows.append({"twin": label, "dataset": ds, "mode": "clean", "attack": "clean", "magnitude": 0,
                     "auc": np.nan, "rate": float((cl.twin > thr[ds]).mean())})
        for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
            rows.append({"twin": label, "dataset": ds, "mode": mode, "attack": a, "magnitude": m,
                         "auc": roc_auc(cl.twin, gg.twin), "rate": float((gg.twin > thr[ds]).mean())})
det = pd.DataFrame(rows)
det.to_csv(OUT_DIR / "cutoff_test_detection.csv", index=False)
strict = {label: max(thr.values()) for label, (thr, _, _) in results.items()}
ctrl_fpr = pd.DataFrame({label: ctrl.groupby("dataset").twin.apply(lambda s, t=strict[label]: float((s > t).mean()))
                         for label, (_, _, ctrl) in results.items()})
ctrl_fpr.to_csv(OUT_DIR / "cutoff_tier_c_false_alarms.csv")
fit = pd.DataFrame({label: test.drop_duplicates(["cell", "cycle"]).groupby("dataset").fit_rmse_mV.median()
                    for label, (_, test, _) in results.items()})
print("median fit error on history cycles (mV):"); print(fit.round(1).to_string())
print("Tier C false alarms (strictest Tier V threshold):"); print(ctrl_fpr.round(3).to_string())"""),
md("## 3. Summary"),
code("""KEY = [("voltage_bias_mV", 15), ("voltage_bias_mV", 25), ("voltage_bias_mV", 50), ("voltage_drift_mV", 50),
       ("current_gain_pct", 2), ("current_gain_pct", 5), ("current_gain_pct", 10), ("current_offset_pct", 1),
       ("current_offset_pct", 2), ("coordinated_pct", 5), ("coordinated_pct", 10), ("voltage_freeze", 1)]
key = det.set_index(["attack", "magnitude"]).loc[KEY].reset_index()
comp = key.pivot_table(index=["dataset", "attack", "magnitude"], columns=["twin", "mode"], values="auc").round(2)
comp.to_csv(OUT_DIR / "cutoff_key_auc.csv")
mean = key.groupby(["dataset", "twin", "mode"]).auc.mean().unstack("mode").round(3)
fa = det[det.attack == "clean"].pivot(index="dataset", columns="twin", values="rate").round(3)
print(comp.to_string()); print(); print(mean.to_string()); print(); print("clean test false alarms:"); print(fa.to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
x = np.arange(len(KEY))
for ax, ds in zip(axes, ("HUST", "XJTU")):
    for label, st in (("current twin", "C3--o"), ("chosen twin", "C0-s")):
        for mode, alpha in (("start", 1.0), ("random", 0.5)):
            g = key[(key.dataset == ds) & (key.twin == label) & (key["mode"] == mode)].set_index(["attack", "magnitude"]).loc[KEY]
            ax.plot(x, g.auc, st, alpha=alpha, ms=4, label=f"{label}, {mode}")
    ax.axhline(0.5, color="0.6", lw=0.8)
    ax.set_xticks(x, [f"{a.split('_')[0]} {a.split('_')[1]} {m:g}" for a, m in KEY], rotation=55, ha="right", fontsize=8)
    ax.set_title(f"{ds} test cells"); ax.grid(alpha=0.3)
axes[0].set_ylabel("AUC (onset-free)"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "cutoff_auc.png", dpi=150); plt.close()
display(Image(OUT_DIR / "cutoff_auc.png"))
(OUT_DIR / "cutoff_report.md").write_text("\\n".join([
    "# Twin near the cut-off voltages (Notebook 22)", "", f"Chosen on validation: **{CHOSEN}**.", "",
    "## Validation sweep (mean onset-free twin AUC)", "```", sweep.round(3).to_string(index=False), "```", "",
    "## Test: mean AUC over key settings", "```", mean.to_string(), "```", "",
    "## Test: clean false alarms", "```", fa.to_string(), "```", "",
    "## Test: AUC at key settings", "```", comp.to_string(), "```", "",
    "## Median twin fit error (mV)", "```", fit.round(1).to_string(), "```", "",
    "## Tier C false alarms", "```", ctrl_fpr.round(3).to_string(), "```"]))
print("✓ report:", OUT_DIR / "cutoff_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "22_twin_near_cutoff.ipynb")
print("wrote notebooks/22_twin_near_cutoff.ipynb")
