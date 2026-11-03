"""Generate notebooks/23_stronger_baselines.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Stronger Detection Baselines

Notebook 19 compares the open-loop twin with an EKF, an ARX predictor and a voltage range check under the onset-free protocol (reference from the history cycles only, whole cycle scored, attacks starting at 30 %, at the first sample, at a random point or in an earlier cycle). This notebook adds:

* **EKF tuning.** The original EKF (state: charge offset; process noise (1e-3 x charge span)^2 per sample; measurement noise = the twin's fit variance; initial variance (0.1 x span)^2; score = largest 20-sample window mean of nu^2/S relative to its median on the history cycles) is re-run over a grid of process-noise shares and measurement-noise scales, and the best setting on validation cells is used.
* **EKF with sensor-bias states.** The state also holds a voltage-sensor bias and a current-sensor offset; the score is how far those estimates move from the values the filter settles on over the clean history cycles. Tuned on the same kind of grid.
* **State-of-charge disagreement check.** Coulomb-counted charge against the charge read from (voltage, current) through a nearest-neighbour lookup built from the history cycles.
* **Isolation forest.** A data-driven detector on 21 statistics of the raw cycle (no battery model), trained per dataset on clean cycles of the training cells.

All baselines are scored on exactly the cycles, histories, attacks and onsets of Notebook 19 (`detect.blind_cases`), and their alarm thresholds give 1 % false alarms on clean validation cycles. The twin's scores are the saved Notebook 19 test scores."""),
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
from battery_loader.baselines import evaluate_cell_baselines, fit_isolation_forest, isolation_scores
from battery_loader.detect import roc_auc, threshold_at_fpr, ONSET_MODES
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 15))
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
ONSET = json.loads((OUTPUTS / "m3_onset" / "onset_config.json").read_text())
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
def cells(split, datasets=("HUST", "XJTU")):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed
            and (datasets is None or c.split("/")[0] in datasets) and c in STREAM_CELLS]
def run(cell_list, **kw):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_baselines)(groups[c], c, twin_kw=TWIN_KW,
                                                                     max_eval_cycles=MAX_EVAL, **kw) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])
def mean_auc(df, col):
    out = {}
    for ds, g in df.groupby("dataset"):
        cl = g[g["mode"] == "clean"]
        out[ds] = float(np.mean([roc_auc(cl[col], gg[col]) for _, gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"])]))
    return out
print(f"✓ val {len(cells('val'))}, test {len(cells('test'))}, train {len(cells('train'))} timed HUST/XJTU cells; {N_JOBS} workers")"""),
md("## 1. Validation: tune the EKF and the bias EKF"),
code("""EKF_GRID = {f"q{q:g}_r{r:g}": (q, r) for q in (1e-4, 1e-3, 1e-2) for r in (1.0, 10.0)}
BIAS_GRID = {f"q1e-3_r{r:g}": (1e-3, r) for r in (1.0, 10.0)}
t0 = time.time()
val = run(cells("val"), modes=("start", "random"), ekf_grid=EKF_GRID, bias_grid=BIAS_GRID, features=True)
print(f"validation: {val.cell.nunique()} cells, {len(val):,} rows ({time.time() - t0:.0f} s)")
tune = []
for name in EKF_GRID:
    tune.append({"detector": "EKF", "setting": name, **mean_auc(val, f"ekf_{name}")})
for name in BIAS_GRID:
    tune.append({"detector": "bias EKF", "setting": name, **mean_auc(val, f"ekf_bias_{name}")})
tune = pd.DataFrame(tune)
tune["mean"] = tune[["HUST", "XJTU"]].mean(axis=1)
tune.to_csv(OUT_DIR / "baseline_tuning.csv", index=False)
best_ekf = tune[tune.detector == "EKF"].sort_values("mean", ascending=False).iloc[0].setting
best_bias = tune[tune.detector == "bias EKF"].sort_values("mean", ascending=False).iloc[0].setting
print(tune.round(3).to_string(index=False))
print("chosen:", best_ekf, best_bias)"""),
md("## 2. Isolation forest on clean training cycles"),
code("""t0 = time.time()
train_clean = run(cells("train"), attacks={}, modes=(), soc_check=False, features=True)
forest = fit_isolation_forest(train_clean)
val["iforest"] = isolation_scores(forest, val)
print(f"isolation forest trained on {len(train_clean)} clean training cycles ({time.time() - t0:.0f} s);",
      "validation mean AUC", {k: round(v, 3) for k, v in mean_auc(val, "iforest").items()})"""),
md("## 3. Held-out test cells (scored once)"),
code("""DET = {"EKF (original)": "ekf_q0.001_r1", "EKF (tuned)": f"ekf_{best_ekf}", "bias EKF (tuned)": f"ekf_bias_{best_bias}",
       "SoC check": "soc_check", "isolation forest": "iforest"}
t0 = time.time()
test = run(cells("test"), ekf_grid={k: EKF_GRID[k] for k in {"q0.001_r1", best_ekf}},
           bias_grid={best_bias: BIAS_GRID[best_bias]}, features=True)
test["iforest"] = isolation_scores(forest, test)
twin = pd.read_parquet(OUTPUTS / "m3_onset" / "onset_test_scores.parquet")
keys = ["cell", "cycle", "mode", "attack", "magnitude"]
test = test.merge(twin[keys + ["twin", "m3"]], on=keys, how="left")
assert test.twin.notna().all(), "twin scores must cover the same cases"
test[keys + ["dataset", "onset_frac", "twin", "m3"] + [c for c in DET.values() if c in test]].to_parquet(
    OUT_DIR / "baseline_test_scores.parquet", index=False)
print(f"✓ {test.cell.nunique()} test cells, {len(test):,} rows ({time.time() - t0:.0f} s)")
DET = {"Twin (proposed)": "twin", **DET}
thr = {(ds, col): threshold_at_fpr(g[g["mode"] == "clean"][col], 0.01)
       for ds, g in val.groupby("dataset") for col in DET.values() if col in val}
for ds in ("HUST", "XJTU"):
    thr[(ds, "twin")] = ONSET["thresholds"][f"{ds}/twin"]
rows = []
for ds, g in test.groupby("dataset"):
    cl = g[g["mode"] == "clean"]
    for label, col in DET.items():
        rows.append({"dataset": ds, "detector": label, "mode": "clean", "attack": "clean", "magnitude": 0,
                     "auc": np.nan, "rate": float((cl[col] > thr[(ds, col)]).mean())})
        for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
            rows.append({"dataset": ds, "detector": label, "mode": mode, "attack": a, "magnitude": m,
                         "auc": roc_auc(cl[col], gg[col]), "rate": float((gg[col] > thr[(ds, col)]).mean())})
det = pd.DataFrame(rows)
det.to_csv(OUT_DIR / "baseline_test_detection.csv", index=False)"""),
md("## 4. Tier C genuine ageing: false alarms"),
code("""ctrl = run(cells("control", None), attacks={}, modes=(), ekf_grid={k: EKF_GRID[k] for k in {"q0.001_r1", best_ekf}},
           bias_grid={best_bias: BIAS_GRID[best_bias]}, features=True)
ctrl["iforest"] = np.nan        # no training cycles for Tier C datasets: not applicable
strict = {col: max(v for (ds, c), v in thr.items() if c == col) for col in DET.values()}
ctrl_fpr = pd.DataFrame({label: ctrl.groupby("dataset")[col].apply(lambda s, t=strict[col]: float((s > t).mean()))
                         for label, col in DET.items() if col in ctrl and col != "twin"})
ctrl_fpr.to_csv(OUT_DIR / "baseline_tier_c_false_alarms.csv")
print(ctrl_fpr.round(3).to_string())"""),
md("## 5. Summary"),
code("""KEY = [("voltage_bias_mV", 15), ("voltage_bias_mV", 25), ("voltage_bias_mV", 50), ("voltage_drift_mV", 50),
       ("current_gain_pct", 2), ("current_gain_pct", 5), ("current_gain_pct", 10), ("current_offset_pct", 1),
       ("current_offset_pct", 2), ("coordinated_pct", 5), ("coordinated_pct", 10), ("voltage_freeze", 1)]
key = det.set_index(["attack", "magnitude"]).loc[KEY].reset_index()
mean = key.groupby(["dataset", "detector", "mode"]).auc.mean().unstack("mode")[list(ONSET_MODES)].round(3)
fa = det[det.attack == "clean"].pivot(index="detector", columns="dataset", values="rate").round(3)
start = key[key["mode"] == "start"].pivot_table(index=["dataset", "attack", "magnitude"], columns="detector", values="auc").round(2)
mean.to_csv(OUT_DIR / "baseline_mean_auc.csv"); start.to_csv(OUT_DIR / "baseline_key_auc_start.csv")
print(mean.to_string()); print(); print("clean test false alarms (1 % validation threshold):"); print(fa.to_string())
print(); print("AUC with the attack from the first sample:"); print(start.to_string())
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
x = np.arange(len(KEY))
for ax, ds in zip(axes, ("HUST", "XJTU")):
    for (label, _), st in zip(DET.items(), ["k-o", "C3--v", "C1-^", "C2-s", "C0-D", "C4-x"]):
        g = key[(key.dataset == ds) & (key.detector == label) & (key["mode"] == "random")].set_index(["attack", "magnitude"]).loc[KEY]
        ax.plot(x, g.auc, st, ms=4, label=label)
    ax.axhline(0.5, color="0.6", lw=0.8)
    ax.set_xticks(x, [f"{a.split('_')[0]} {a.split('_')[1]} {m:g}" for a, m in KEY], rotation=55, ha="right", fontsize=8)
    ax.set_title(f"{ds} test cells, attack at a random point"); ax.grid(alpha=0.3)
axes[0].set_ylabel("AUC"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "baseline_auc.png", dpi=150); plt.close()
display(Image(OUT_DIR / "baseline_auc.png"))
(OUT_DIR / "baseline_config.json").write_text(json.dumps({"ekf_grid": EKF_GRID, "bias_grid": BIAS_GRID, "best_ekf": best_ekf,
    "best_bias": best_bias, "thresholds": {f"{k[0]}/{k[1]}": v for k, v in thr.items()}}))
(OUT_DIR / "baseline_report.md").write_text("\\n".join([
    "# Stronger detection baselines (Notebook 23)", "",
    "Onset-free protocol of Notebook 19; thresholds at 1 % false alarms on clean validation cycles.", "",
    "## Validation tuning (mean AUC, start and random onsets)", "```", tune.round(3).to_string(index=False), "```", "",
    f"Chosen EKF: `{best_ekf}`; chosen bias EKF: `{best_bias}`.", "",
    "## Test: mean AUC over key settings", "```", mean.to_string(), "```", "",
    "## Test: clean false alarms", "```", fa.to_string(), "```", "",
    "## Test: AUC with the attack from the first sample", "```", start.to_string(), "```", "",
    "## Tier C false alarms", "```", ctrl_fpr.round(3).to_string(), "```"]))
print("✓ report:", OUT_DIR / "baseline_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "23_stronger_baselines.ipynb")
print("wrote notebooks/23_stronger_baselines.ipynb")
