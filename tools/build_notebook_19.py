"""Generate notebooks/19_detection_without_known_onset.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Attack Detection Without a Known Attack Onset

Notebook 14 starts every attack at 30 % of the cycle and uses the clean first 30 % as a reference: the twin's charge offset is aligned on it, its residual is standardised with its median and MAD, and only the part after onset is scored. The EKF and ARX baselines are also compared with their own pre-onset behaviour. A deployed BMS has no such clean stretch.

Here every detector takes its reference only from the cell's **history cycles** (the two earlier cycles the twin is fitted on), and the **whole evaluated cycle** is scored:

* **twin**: residual standardised with the median and MAD of the twin residual on the history cycles. The charge offset is either not aligned (`none`, the cycle's Coulomb count starts at zero, as in the fit) or aligned on the whole evaluated cycle (`cycle`), which an attacker can influence. The choice is made on validation cells.
* **ekf**: largest innovation window of the cycle relative to the median window on the history cycles.
* **arx**: CUSUM of the one-step errors minus their mean on the history cycles.
* **limits**: voltage outside the history range anywhere in the cycle.

Attacks start at four points: `fixed30` (30 % of the cycle, as before), `start` (first sample), `random` (uniform in the first 90 % of the cycle) and `earlier` (the attack began in a previous cycle: active from the first sample, with a drift already at its final value). The twin's history cycles are assumed clean, as in Notebook 14; an attack inside the history is a separate experiment.

Cells, cycles, twin settings and the 1 %-false-alarm threshold rule are those of Notebook 14; thresholds are set on clean validation cycles and the test cells are scored once."""),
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
from battery_loader.detect import evaluate_cell_blind, roc_auc, threshold_at_fpr, ATTACKS, ONSET_MODES
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_onset"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 15))            # as Notebook 14
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]   # chosen in Notebook 14
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
TIER_V = ["HUST", "XJTU", "Farasis"]
def cells(split, datasets=None):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and (datasets is None or c.split("/")[0] in datasets)
            and c in STREAM_CELLS]
ALIGNS = ("none", "cycle")
print(f"✓ twin settings {TWIN_KW}; timed cells: val {len(cells('val', TIER_V))}, test {len(cells('test', TIER_V))}, "
      f"control {len(cells('control'))}; {N_JOBS} workers")"""),
code("""def run(cell_list, **kw):
    \"\"\"Onset-free scores for a list of cells, one worker per cell.\"\"\"
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_blind)(groups[c], c, twin_kw=TWIN_KW,
                                                                 max_eval_cycles=MAX_EVAL, **kw) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])

def auc_rows(df, detectors):
    out = []
    for ds, g in df.groupby("dataset"):
        cl = g[g["mode"] == "clean"]
        for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
            out.append({"dataset": ds, "mode": mode, "attack": a, "magnitude": m,
                        **{d: roc_auc(cl[d], gg[d]) for d in detectors}})
    return pd.DataFrame(out)"""),
md("## 1. Validation: twin alignment and alarm thresholds"),
code("""t0 = time.time()
val = run(cells("val", TIER_V), aligns=ALIGNS)
val_auc = auc_rows(val, [f"twin_{a}" for a in ALIGNS])
choice = {a: float(val_auc[f"twin_{a}"].mean()) for a in ALIGNS}
ALIGN = max(choice, key=choice.get)
print(f"validation: {val.cell.nunique()} cells, {len(val):,} rows ({time.time() - t0:.0f} s)")
print("mean validation twin AUC by alignment:", {k: round(v, 3) for k, v in choice.items()}, "-> chosen:", ALIGN)
BASE = ["twin", "ekf", "arx", "limits"]
DETECTORS = BASE + ["m3"]
val["twin"] = val[f"twin_{ALIGN}"]
clean_val = val[val["mode"] == "clean"]
thresholds = {(ds, d): threshold_at_fpr(g[d], 0.01) for ds, g in clean_val.groupby("dataset") for d in BASE}
comp_thr = {(ds, d): threshold_at_fpr(g[d], 0.005) for ds, g in clean_val.groupby("dataset") for d in ("twin", "limits")}
def add_m3(df):
    # combined detector as in Notebook 14: twin OR limits, each at 0.5 % validation false alarms
    df = df.copy()
    tt = df.dataset.map(lambda ds: comp_thr[(ds, "twin")])
    tl = df.dataset.map(lambda ds: comp_thr[(ds, "limits")])
    df["m3"] = np.maximum(df.twin / tt.clip(lower=1e-9), df.limits / tl.clip(lower=1e-9))
    return df
for ds in clean_val.dataset.unique():
    thresholds[(ds, "m3")] = 1.0
(OUT_DIR / "onset_config.json").write_text(json.dumps({"align": ALIGN, "val_twin_auc": choice,
                                                         "thresholds": {f"{k[0]}/{k[1]}": v for k, v in thresholds.items()}}))"""),
md("## 2. Held-out test cells (scored once)"),
code("""t0 = time.time()
test = run(cells("test", TIER_V), aligns=(ALIGN,))
test["twin"] = test[f"twin_{ALIGN}"]
test = add_m3(test)
test.to_parquet(OUT_DIR / "onset_test_scores.parquet", index=False)
print(f"✓ {test.cell.nunique()} test cells, {len(test):,} rows ({time.time() - t0:.0f} s)")

rows = []
for ds, g in test.groupby("dataset"):
    cl = g[g["mode"] == "clean"]
    rows.append({"dataset": ds, "mode": "clean", "attack": "clean (false alarms)", "magnitude": 0,
                 **{f"{d}_rate": float((cl[d] > thresholds[(ds, d)]).mean()) for d in DETECTORS}})
    for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
        rows.append({"dataset": ds, "mode": mode, "attack": a, "magnitude": m,
                     **{f"{d}_rate": float((gg[d] > thresholds[(ds, d)]).mean()) for d in DETECTORS},
                     **{f"{d}_auc": roc_auc(cl[d], gg[d]) for d in DETECTORS}})
det = pd.DataFrame(rows)
det.to_csv(OUT_DIR / "onset_test_detection.csv", index=False)
print("False alarms on clean test cycles:")
print(det[det["mode"] == "clean"][["dataset"] + [f"{d}_rate" for d in DETECTORS]].round(3).to_string(index=False))"""),
md("""## 3. Comparison with the known-onset protocol of Notebook 14

`known onset` is the saved Notebook 14 result (attack at 30 %, clean pre-onset reference). The other columns use the history reference only."""),
code("""old = pd.read_csv(OUTPUTS / "m3_v2" / "m3_v2_test_detection.csv")
old = old[~old.attack.str.startswith("clean")]
KEY = [("voltage_bias_mV", 15), ("voltage_bias_mV", 25), ("voltage_bias_mV", 50), ("voltage_drift_mV", 50),
       ("current_gain_pct", 2), ("current_gain_pct", 5), ("current_gain_pct", 10), ("current_offset_pct", 1),
       ("current_offset_pct", 2), ("coordinated_pct", 5), ("coordinated_pct", 10), ("voltage_freeze", 1)]
comp = []
for ds in ("HUST", "XJTU"):
    for a, m in KEY:
        o = old[(old.dataset == ds) & (old.attack == a) & (old.magnitude == m)]
        rec = {"dataset": ds, "attack": a, "magnitude": m,
               "twin known onset": float(o.twin_auc.iloc[0]), "EKF known onset": float(o.ekf_auc.iloc[0])}
        for mode in ONSET_MODES:
            n = det[(det.dataset == ds) & (det["mode"] == mode) & (det.attack == a) & (det.magnitude == m)]
            rec[f"twin {mode}"] = float(n.twin_auc.iloc[0])
            rec[f"EKF {mode}"] = float(n.ekf_auc.iloc[0])
        comp.append(rec)
comp = pd.DataFrame(comp)
comp.to_csv(OUT_DIR / "onset_vs_known_onset.csv", index=False)
cols = ["dataset", "attack", "magnitude", "twin known onset"] + [f"twin {m}" for m in ONSET_MODES] + \\
       ["EKF known onset"] + [f"EKF {m}" for m in ONSET_MODES]
print(comp[cols].round(2).to_string(index=False))"""),
md("## 4. Tier C genuine ageing: false alarms with the history reference"),
code("""ctrl = run(cells("control"), aligns=(ALIGN,), attacks={}, modes=(), ekf=True)
ctrl["twin"] = ctrl[f"twin_{ALIGN}"]
strict = {d: max(v for (ds, dd), v in thresholds.items() if dd == d) for d in BASE}   # no Tier C validation cells
ctrl["m3"] = np.maximum(ctrl.twin / max(v for (ds, d), v in comp_thr.items() if d == "twin"),
                        ctrl.limits / max(max(v for (ds, d), v in comp_thr.items() if d == "limits"), 1e-9))
strict["m3"] = 1.0
ctrl_fpr = ctrl.groupby("dataset").apply(lambda g: pd.Series({d: float((g[d] > strict[d]).mean()) for d in DETECTORS}))
ctrl_fpr["cycles"] = ctrl.groupby("dataset").size()
ctrl_fpr.to_csv(OUT_DIR / "onset_tier_c_false_alarms.csv")
print(ctrl_fpr.round(3).to_string())"""),
md("## 5. Figure and report"),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
labels = [f"{a.split('_')[0]} {a.split('_')[1]} {m:g}" for a, m in KEY]
x = np.arange(len(KEY))
for ax, ds in zip(axes, ("HUST", "XJTU")):
    c = comp[comp.dataset == ds]
    ax.plot(x, c["twin known onset"], "k-o", label="twin, known onset (Notebook 14)")
    for mode, col in zip(ONSET_MODES, ["C0", "C1", "C2", "C3"]):
        ax.plot(x, c[f"twin {mode}"], "-s", color=col, ms=4, label=f"twin, history reference, {mode}")
    ax.plot(x, c["EKF start"], "--", color="0.5", label="EKF, history reference, start")
    ax.axhline(0.5, color="0.6", lw=0.8)
    ax.set_xticks(x, labels, rotation=55, ha="right", fontsize=8); ax.set_title(f"{ds} test cells"); ax.grid(alpha=0.3)
axes[0].set_ylabel("AUC"); axes[1].legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig(OUT_DIR / "onset_auc.png", dpi=150); plt.close()
display(Image(OUT_DIR / "onset_auc.png"))
summary = comp.groupby("dataset")[[c for c in comp.columns if c.startswith("twin") or c.startswith("EKF")]].mean().round(3)
(OUT_DIR / "onset_report.md").write_text("\\n".join([
    "# Detection without a known attack onset (Notebook 19)", "",
    f"Twin alignment chosen on validation: `{ALIGN}` (mean validation twin AUC {json.dumps({k: round(v, 3) for k, v in choice.items()})}).",
    "References come from the history cycles only; the whole evaluated cycle is scored.", "",
    "## Test false alarms on clean cycles", "```",
    det[det["mode"] == "clean"][["dataset"] + [f"{d}_rate" for d in DETECTORS]].round(3).to_string(index=False), "```", "",
    "## Test AUC, key settings (known onset = Notebook 14)", "```", comp[cols].round(2).to_string(index=False), "```", "",
    "## Mean over key settings", "```", summary.to_string(), "```", "",
    "## Tier C false alarms", "```", ctrl_fpr.round(3).to_string(), "```"]))
print(summary.to_string())
print("✓ report:", OUT_DIR / "onset_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "19_detection_without_known_onset.ipynb")
print("wrote notebooks/19_detection_without_known_onset.ipynb")
