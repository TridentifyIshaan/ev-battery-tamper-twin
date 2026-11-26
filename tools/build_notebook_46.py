"""Generate notebooks/46_primary_evaluation.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Primary Evaluation: Onset-Free, Consecutive Cycles, the Fused Open-Loop Detector

Faculty review of Draft 11, comments 1, 2, 4, 7 and 9. This notebook produces the headline detection numbers of the revised paper under the protocol a deployed BMS can actually run:

* **no known onset**: every detector takes its reference only from earlier cycles and scores the whole cycle;
* **consecutive cycles**: the twin and the SoC check are refitted on the two previous cycles of a run of ten consecutive cycles (the stored-cycle protocol becomes a robustness check);
* **the fused open-loop detector** (twin + SoC check + archive repeat check, one 1 % false-alarm budget; Notebook 45), against its components and two closed-loop EKFs on the same model (the Draft 11 default, and the setting with the lowest SoC error in the sweep of Notebook 43).

Scored once: the HUST and XJTU **test** cells under every attack in every onset mode and replays of earlier cycles; the 60 **Tier C** cells (genuine ageing, never attacked) clean; and the **drive-like field cells** (NASA randomized usage, the CALCE drive-cycle cell, the XJTU random-walk cells) under the same attacks.

**One threshold rule** for the negative-control table (comment 9): every detector at 1 % false alarms on clean HUST or XJTU validation cycles (the fused detector: 1 % for the union); datasets without validation cells use the pooled fused detector and, for single detectors, the stricter of the HUST and XJTU thresholds (the repeat check: its scale-free version, see Notebook 45)."""),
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
from battery_loader.detect import ONSET_MODES, roc_auc, threshold_at_fpr
from battery_loader.fused import calibrate, evaluate_cell_fused
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_primary"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
CFG = json.loads((OUTPUTS / "m3_fused" / "fused_config.json").read_text())
TWIN_KW, REPEAT, BUDGET = CFG["twin_kw"], CFG["repeat_score"], CFG["budget"]
EKF = {"default": (1e-3, 1.0), "best_soc": (1e-5, 100.0)}     # Draft 11 default; lowest SoC error in Notebook 43
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, pred=lambda c: True):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and pred(c)]
TEST = cells("test", lambda c: c.startswith(("HUST/", "XJTU/")) and not c.startswith("XJTU/RW_"))
CTRL = cells("control")
timed = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & audit.runs.notna()])
# NASA random-walk runs are consecutive complete cycles, but the segmentation skips cycle numbers between them
FIELD = [c for c in b.manifest["splits"].get("field", []) if c in timed] + \
        [c for c in cells("test") + cells("val") + cells("train") if c.startswith("XJTU/RW_")]
FIELD = sorted(set(FIELD))
print(len(TEST), "test cells;", len(CTRL), "Tier C;", len(FIELD), "field:", pd.Series([c.split("/")[0] + ("/RW" if "/RW_" in c else "") for c in FIELD]).value_counts().to_dict())"""),
md("## 1. Detectors from the validation cells (frozen in Notebooks 43 and 45)"),
code("""val = pd.read_parquet(OUTPUTS / "m3_fused" / "fused_val_scores.parquet")
def with_repeat(df, key):
    return df.assign(repeat=df[REPEAT[key]])
DET = {ds: calibrate(with_repeat(g[g["mode"] == "clean"], ds), ("twin", "soc_check", "repeat"), BUDGET) for ds, g in val.groupby("dataset")}
DET["pooled"] = calibrate(with_repeat(val[val["mode"] == "clean"], "pooled"), ("twin", "soc_check", "repeat"), BUDGET)
for k, d in DET.items():
    assert abs(d.union_fpr - CFG["detectors"][k]["union_fpr"]) < 1e-9, k
# single-detector thresholds at 1 % on clean validation cycles
ekf_val = pd.read_parquet(OUTPUTS / "m3_ekf_sweep" / "ekf_sweep_val_scores.parquet")
ekf_val = ekf_val[ekf_val["mode"] == "clean"]
COL_EKF = {"default": "ekf_q-3_r+0", "best_soc": "ekf_q-5_r+2"}
SINGLE = ["twin", "soc_check", "repeat", "ekf_default", "ekf_best_soc"]
THR = {}
for ds in ("HUST", "XJTU"):
    cl = with_repeat(val[(val["mode"] == "clean") & (val.dataset == ds)], ds)
    for c in ("twin", "soc_check", "repeat"):
        THR[(ds, c)] = threshold_at_fpr(cl[c].dropna(), 0.01)
    for n, col in COL_EKF.items():
        THR[(ds, f"ekf_{n}")] = threshold_at_fpr(ekf_val[ekf_val.dataset == ds][col], 0.01)
for c in ("twin", "soc_check", "ekf_default", "ekf_best_soc"):
    THR[("pooled", c)] = max(THR[("HUST", c)], THR[("XJTU", c)])
THR[("pooled", "repeat")] = threshold_at_fpr(with_repeat(val[val["mode"] == "clean"], "pooled").repeat.dropna(), 0.01)
print({f"{k[0]}/{k[1]}": round(v, 3) for k, v in THR.items()})
def key_of(ds):
    return ds if ds in ("HUST", "XJTU") else "pooled\""""),
md("## 2. Score test, Tier C and field cells (once)"),
code("""def run(cell_list, attacks, modes, gaps):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_fused)(groups[c], c, attacks, modes, TWIN_KW, gaps, ekf_settings=EKF)
                                    for c in cell_list)
    df = pd.DataFrame([r for p in parts for r in p])
    df["group"] = [("XJTU-RW" if "/RW_" in c else c.split("/")[0]) for c in df.cell]
    return df
t0 = time.time()
test = run(TEST, ATT, ONSET_MODES, (1, 4, 10, 24)); print(f"test {len(test)} ({time.time() - t0:.0f} s)")
ctrl = run(CTRL, {}, (), ()); print(f"Tier C {len(ctrl)} ({time.time() - t0:.0f} s)")
field = run(FIELD, ATT, ONSET_MODES, (1, 4, 10, 24)); print(f"field {len(field)} ({time.time() - t0:.0f} s)")
for n, df in (("test", test), ("tier_c", ctrl), ("field", field)):
    df.to_parquet(OUT_DIR / f"primary_{n}_scores.parquet", index=False)
def add_scores(df):
    out = []
    for grp, g in df.groupby("group"):
        k = key_of(grp); g = with_repeat(g, k)
        g = g.assign(fused=DET[k].score(g), alarm_fused=DET[k].alarm(g))
        for c in SINGLE:
            g[f"alarm_{c}"] = g[c] > THR[(k, c)]
        out.append(g)
    return pd.concat(out)
test, ctrl, field = add_scores(test), add_scores(ctrl), add_scores(field)"""),
md("## 3. Detection (test and field cells)"),
code("""DETS = ["fused"] + SINGLE
def detection(df):
    rows = []
    for grp, g in df.groupby("group"):
        cl = g[g["mode"] == "clean"]
        for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
            rows.append({"group": grp, "mode": mode, "attack": a, "magnitude": m, "n": len(gg),
                         **{f"auc_{d}": roc_auc(cl[d].dropna(), gg[d].dropna()) for d in DETS},
                         **{f"rate_{d}": float(gg[f"alarm_{d}"].mean()) for d in DETS}})
    return pd.DataFrame(rows)
det = pd.concat([detection(test), detection(field)]); det.to_csv(OUT_DIR / "primary_detection.csv", index=False)
fam = det.groupby(["group", "attack"])[[f"auc_{d}" for d in DETS] + ["rate_fused"]].mean()
mode = det.groupby(["group", "mode"])[[f"auc_{d}" for d in DETS] + ["rate_fused"]].mean()
fam.to_csv(OUT_DIR / "primary_by_family.csv"); mode.to_csv(OUT_DIR / "primary_by_mode.csv")
pd.set_option("display.width", 250)
print(fam.round(3).to_string()); print(); print(mode.round(3).to_string())"""),
md("## 4. One negative-control table (comment 9)"),
code("""def false_alarms(df, label):
    rows = []
    for grp, g in df[df["mode"] == "clean"].groupby("group"):
        rows.append({"cells": label, "group": grp, "cycles": len(g), "n_cells": g.cell.nunique(),
                     "reference": "HUST/XJTU validation of the same dataset" if key_of(grp) != "pooled" else "pooled HUST+XJTU validation",
                     **{d: float(g[f"alarm_{d}"].mean()) for d in DETS}})
    return pd.DataFrame(rows)
neg = pd.concat([false_alarms(test, "test (clean)"), false_alarms(ctrl, "Tier C (genuine ageing)"), false_alarms(field, "field (clean)")])
neg.to_csv(OUT_DIR / "negative_control.csv", index=False)
print(neg.round(4).to_string(index=False))"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, grp in zip(axes, ("HUST", "XJTU")):
    g = fam.xs(grp, level="group")
    x = np.arange(len(g)); w = 0.8 / len(DETS)
    for k, d in enumerate(DETS):
        ax.bar(x + k * w, g[f"auc_{d}"], w, label=d)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(g.index, rotation=30, ha="right", fontsize=8)
    ax.axhline(0.5, color="k", lw=0.6); ax.set_ylim(0.3, 1.02); ax.set_ylabel("mean AUC (onset-free, consecutive cycles)")
    ax.set_title(f"{grp} test cells"); ax.grid(alpha=0.3, axis="y")
axes[0].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(OUT_DIR / "primary_detection.png", dpi=150); plt.close(); display(Image(OUT_DIR / "primary_detection.png"))
(OUT_DIR / "primary_config.json").write_text(json.dumps({"ekf": EKF, "thresholds": {f"{k[0]}/{k[1]}": v for k, v in THR.items()},
    "fused": {k: d.to_dict() for k, d in DET.items()}, "test_cells": TEST, "field_cells": FIELD, "n_control": len(CTRL)}, indent=1, default=float))
(OUT_DIR / "primary_report.md").write_text("\\n".join([
    "# Primary evaluation (Notebook 46): onset-free, consecutive cycles, fused open-loop detector", "",
    "## Mean AUC by attack family (mean over magnitudes and onset modes)", "```", fam.round(3).to_string(), "```", "",
    "## Mean AUC by onset mode", "```", mode.round(3).to_string(), "```", "",
    "## Negative control: clean false-alarm rate of every detector at its 1 % validation threshold", "```", neg.round(4).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "primary_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "46_primary_evaluation.ipynb")
print("wrote notebooks/46_primary_evaluation.ipynb")
