"""Generate notebooks/47_drive_cycle_evaluation.ipynb (runs locally on outputs/real_bundle_drive)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Drive-Cycle Evaluation: Stanford Onori UDDS Ageing Cells

Faculty review of Draft 11, comment 7: the twin had only been shown on laboratory cycling, and the drive-like cells of the corpus (NASA randomized usage, one CALCE cell) left every detector at chance. This notebook evaluates the same onset-free, consecutive-cycle protocol as Notebook 46 on **real drive-cycle ageing data that was not used to design anything**:

* **Stanford Energy Control Lab, Pozzato, Allam and Onori (2022)**, 10 LG INR21700-M50T (NMC/graphite-Si) cells aged for 23 months; each cycle is a CC discharge to 80 % SoC, **UDDS driving to 20 % SoC with regenerative pulses**, and a CC-CV charge (C/4 to 3C). Data from OSF (osf.io/qsabn) via Notebook 42, averaged to 4 s blocks (charge throughput kept), whole cycles kept, 6 runs of 10 consecutive cycles per cell.
* **Split fixed in Notebook 42** (seed 42): 3 validation cells, 7 test cells. All choices (twin variant, thresholds) are made on the validation cells; the test cells are scored once.

Two threshold rules are reported:
1. **in-domain**: the fused detector and every single detector at 1 % false alarms on clean Onori validation cycles;
2. **transfer**: the pooled HUST+XJTU detector of Notebooks 45 and 46, unchanged (a deployment that has no validation cells of the new cell type)."""),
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
OUT_DIR = OUTPUTS / "m3_drive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
CFG = json.loads((OUTPUTS / "m3_fused" / "fused_config.json").read_text())
PRIMARY = json.loads((OUTPUTS / "m3_primary" / "primary_config.json").read_text())
BASE_KW, BUDGET = CFG["twin_kw"], CFG["budget"]
EKF = PRIMARY["ekf"]
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
b = load_bundle(OUTPUTS / "real_bundle_drive")
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
VAL, TEST = b.manifest["splits"]["val"], b.manifest["splits"]["test"]
print("validation:", VAL); print("test:", TEST)
print(audit.loc[VAL + TEST, ["complete_cycles", "runs", "runs_strictly_consecutive", "median_dt_s", "current_p01", "current_p99"]].to_string())"""),
md("""## 1. Twin variant, chosen on the validation cells only

Candidates: the adopted twin (no hysteresis, R0 ≥ 0 with prior), the same with hysteresis, with 30 OCV knots, and with 4 extra knots near each end of the charge range. Score: mean twin AUC over the attack families (random onset), plus the clean fit RMSE."""),
code("""VARIANTS = {"adopted": {}, "hysteresis": {"hysteresis": True}, "knots30": {"n_knots": 30}, "edge_knots": {"edge_knots": 4}}
SEL_ATT = {"voltage_bias_mV": (15, 25), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5), "current_offset_pct": (1,), "coordinated_pct": (5,)}
groups = {c: g for c, g in b.streams.groupby("cell")}
def sel(name, kw, c):
    r = pd.DataFrame(evaluate_cell_fused(groups[c], c, SEL_ATT, ("random",), {**BASE_KW, **kw}, ()))
    return r.assign(variant=name)
t0 = time.time()
selr = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(sel)(n, kw, c) for n, kw in VARIANTS.items() for c in VAL))
rows = []
for n, g in selr.groupby("variant"):
    cl = g[g["mode"] == "clean"]
    aucs = {a: roc_auc(cl.twin.dropna(), gg.twin.dropna()) for a, gg in g[g["mode"] != "clean"].groupby("attack")}
    rows.append({"variant": n, "fit_rmse_mV": cl.fit_rmse_mV.median(), **aucs, "mean_auc": np.mean(list(aucs.values()))})
variant_table = pd.DataFrame(rows).set_index("variant").sort_values("mean_auc", ascending=False)
variant_table.to_csv(OUT_DIR / "twin_variant_selection.csv")
print(variant_table.round(3).to_string(), f"\\n({time.time() - t0:.0f} s)")
CHOSEN = variant_table.index[0]
TWIN_KW = {**BASE_KW, **VARIANTS[CHOSEN]}
EKF_OK = not TWIN_KW.get("hysteresis", False) and not TWIN_KW.get("soc_resistance", False)
print("chosen:", CHOSEN, TWIN_KW, "| EKF baselines:", "on" if EKF_OK else "off (they need the twin without hysteresis)")"""),
md("## 2. Score the validation and test cells (every attack, every onset mode, replays of earlier cycles)"),
code("""def run(cell_list):
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_fused)(groups[c], c, ATT, ONSET_MODES, TWIN_KW, (1, 4, 10, 24),
                                                                ekf_settings=EKF if EKF_OK else None) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])
t0 = time.time()
SAVED = [OUT_DIR / "drive_val_scores.parquet", OUT_DIR / "drive_test_scores.parquet"]
prev_cfg = OUT_DIR / "drive_config.json"
reuse = all(f.is_file() for f in SAVED) and prev_cfg.is_file() and not os.environ.get("RESCORE") and \\
    json.loads(prev_cfg.read_text()).get("twin_kw") == TWIN_KW
if reuse:
    val, test = (pd.read_parquet(f) for f in SAVED); print("scores reused from the previous run (set RESCORE=1 to recompute)")
else:
    val = run(VAL); print(f"validation {len(val)} rows ({time.time() - t0:.0f} s)")
    test = run(TEST); print(f"test {len(test)} rows ({time.time() - t0:.0f} s)")
    val.to_parquet(SAVED[0], index=False); test.to_parquet(SAVED[1], index=False)
# cycles with multi-day rests or CV holds (some protocol blocks hold 4.2 V for about 3 days): more than twice the
# cell's median complete-cycle duration; found on the validation cells (one block of W5), set aside by a rule fixed there
med_dur = b.cycles[b.cycles.complete].groupby("cell").duration_s.median()
dur = b.cycles.set_index(["cell", "cycle"]).duration_s
for df in (val, test):
    df["long_hold"] = dur.loc[list(zip(df.cell, df.cycle))].to_numpy() > 2 * med_dur.loc[df.cell].to_numpy()
print("clean cycles with multi-day holds:", {n: df[df["mode"] == "clean"].groupby("cell").long_hold.sum().loc[lambda x: x > 0].to_dict() for n, df in (("val", val), ("test", test))})"""),
md("""## 3. Detectors: in-domain (Onori validation) and transfer (pooled HUST+XJTU, Notebook 46)"""),
code("""SINGLE = ["twin", "soc_check", "repeat"] + (["ekf_default", "ekf_best_soc"] if EKF_OK else [])
DETS = ["fused"] + SINGLE
REPEAT_IN = "repeat_distance"            # same rule as the HUST and XJTU detectors of Notebook 45
cl_val = val[val["mode"] == "clean"].assign(repeat=lambda d: d[REPEAT_IN])
det_in = calibrate(cl_val, ("twin", "soc_check", "repeat"), BUDGET)
thr_in = {c: threshold_at_fpr(cl_val[c].dropna(), 0.01) for c in SINGLE}
# transfer: the pooled detector rebuilt exactly as in Notebook 46
fval = pd.read_parquet(OUTPUTS / "m3_fused" / "fused_val_scores.parquet")
det_tr = calibrate(fval[fval["mode"] == "clean"].assign(repeat=lambda d: d[CFG["repeat_score"]["pooled"]]), ("twin", "soc_check", "repeat"), BUDGET)
assert abs(det_tr.union_fpr - CFG["detectors"]["pooled"]["union_fpr"]) < 1e-9
thr_tr = {c: PRIMARY["thresholds"][f"pooled/{c}"] for c in SINGLE}
TRANSFER_VALID = TWIN_KW == BASE_KW      # the pooled thresholds belong to the adopted twin
print("in-domain union FPR on validation:", round(det_in.union_fpr, 4), "| transfer valid:", TRANSFER_VALID)
def scored(df, det, thr, repeat_col):
    g = df.assign(repeat=df[repeat_col])
    g = g.assign(fused=det.score(g), alarm_fused=det.alarm(g))
    for c in SINGLE:
        g[f"alarm_{c}"] = g[c] > thr[c]
    return g
RULES = {"in-domain": scored(test, det_in, thr_in, REPEAT_IN)}
# the same, with the multi-day-hold cycles set aside in calibration and in scoring (reported apart below)
cl_val_h = cl_val[~cl_val.long_hold]
det_h = calibrate(cl_val_h, ("twin", "soc_check", "repeat"), BUDGET)
thr_h = {c: threshold_at_fpr(cl_val_h[c].dropna(), 0.01) for c in SINGLE}
RULES["in-domain, holds apart"] = scored(test[~test.long_hold], det_h, thr_h, REPEAT_IN)
held = scored(test[test.long_hold & (test["mode"] == "clean")], det_h, thr_h, REPEAT_IN)
print(f"clean validation cycles: {len(cl_val)} (1 % of them = {0.01 * len(cl_val):.1f} cycles: the 1 % thresholds sit at the sample maximum)")
print("multi-day-hold clean test cycles:", len(held), "| alarms of the hold-apart detector on them:", int(held.alarm_fused.sum()))
if TRANSFER_VALID:
    RULES["transfer"] = scored(test, det_tr, thr_tr, CFG["repeat_score"]["pooled"])"""),
md("## 4. Detection on the test cells (AUC is threshold-free; the alarm rate depends on the rule)"),
code("""def detection(g, rule):
    cl = g[g["mode"] == "clean"]; rows = []
    for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
        rows.append({"rule": rule, "mode": mode, "attack": a, "magnitude": m, "n": len(gg),
                     **{f"auc_{d}": roc_auc(cl[d].dropna(), gg[d].dropna()) for d in DETS},
                     **{f"rate_{d}": float(gg[f"alarm_{d}"].mean()) for d in DETS}})
    return pd.DataFrame(rows)
det = pd.concat([detection(g, r) for r, g in RULES.items()]); det.to_csv(OUT_DIR / "drive_detection.csv", index=False)
COLS = [f"auc_{d}" for d in DETS] + ["rate_fused"]
fam = det.groupby(["rule", "attack"])[COLS].mean(); mode = det.groupby(["rule", "mode"])[COLS].mean()
mag = det[det["mode"] != "replay"].groupby(["rule", "attack", "magnitude"])[COLS].mean()
fam.to_csv(OUT_DIR / "drive_by_family.csv"); mode.to_csv(OUT_DIR / "drive_by_mode.csv"); mag.to_csv(OUT_DIR / "drive_by_magnitude.csv")
pd.set_option("display.width", 250)
print(fam.round(3).to_string()); print(); print(mode.round(3).to_string())"""),
md("## 5. False alarms on clean test cycles, and per cell"),
code("""neg = pd.DataFrame([{"rule": r, "cycles": int((g["mode"] == "clean").sum()), "cells": g.cell.nunique(),
                     **{d: float(g.loc[g["mode"] == "clean", f"alarm_{d}"].mean()) for d in DETS}} for r, g in RULES.items()])
neg.to_csv(OUT_DIR / "drive_false_alarms.csv", index=False); print(neg.round(4).to_string(index=False))
g = RULES["in-domain"]
per_cell = g[g["mode"] == "clean"].groupby("cell")[[f"alarm_{d}" for d in DETS]].mean()
per_cell["fit_rmse_mV"] = g[g["mode"] == "clean"].groupby("cell").fit_rmse_mV.median()
per_cell["auc_fused_attacks"] = [roc_auc(gg.loc[gg["mode"] == "clean", "fused"], gg.loc[~gg["mode"].isin(["clean", "replay"]), "fused"])
                                 for _, gg in g.groupby("cell")]
per_cell.to_csv(OUT_DIR / "drive_per_cell.csv"); print(per_cell.round(3).to_string())"""),
code("""fig, axes = plt.subplots(1, len(RULES), figsize=(7 * len(RULES), 4.5), squeeze=False)
for ax, (rule, _) in zip(axes[0], RULES.items()):
    gg = fam.xs(rule, level="rule"); x = np.arange(len(gg)); w = 0.8 / len(DETS)
    for k, d in enumerate(DETS):
        ax.bar(x + k * w, gg[f"auc_{d}"], w, label=d)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(gg.index, rotation=30, ha="right", fontsize=8)
    ax.axhline(0.5, color="k", lw=0.6); ax.set_ylim(0.3, 1.02); ax.set_ylabel("mean AUC (onset-free, consecutive cycles)")
    ax.set_title(f"Onori UDDS test cells ({rule} thresholds)"); ax.grid(alpha=0.3, axis="y")
axes[0][0].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(OUT_DIR / "drive_detection.png", dpi=150); plt.close(); display(Image(OUT_DIR / "drive_detection.png"))
(OUT_DIR / "drive_config.json").write_text(json.dumps({
    "variant": CHOSEN, "twin_kw": TWIN_KW, "ekf": EKF if EKF_OK else None, "val_cells": VAL, "test_cells": TEST,
    "in_domain": {"fused": det_in.to_dict(), "thresholds": thr_in}, "transfer_valid": TRANSFER_VALID}, indent=1, default=float))
(OUT_DIR / "drive_report.md").write_text("\\n".join([
    "# Drive-cycle evaluation (Notebook 47): Onori UDDS cells, onset-free, consecutive cycles", "",
    f"Validation cells: {', '.join(VAL)}; test cells: {', '.join(TEST)}.", "",
    "## Twin variant (validation cells)", "```", variant_table.round(3).to_string(), "```", f"Chosen: {CHOSEN} {TWIN_KW}", "",
    "## Mean AUC by attack family (test cells)", "```", fam.round(3).to_string(), "```", "",
    "## Mean AUC by onset mode", "```", mode.round(3).to_string(), "```", "",
    "## Mean AUC by magnitude", "```", mag.round(3).to_string(), "```", "",
    "## False alarms on clean test cycles", "```", neg.round(4).to_string(index=False), "```", "",
    f"Clean validation cycles: {len(cl_val)}, so a 1 % threshold sits at the sample maximum (in-domain rules are conservative). "
    f"Multi-day-hold clean test cycles set aside: {len(held)}; alarms of the hold-apart fused detector on them: {int(held.alarm_fused.sum())}.", "",
    "## Per test cell (in-domain rule)", "```", per_cell.round(3).to_string(), "```"]))
print("✓ report:", OUT_DIR / "drive_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "47_drive_cycle_evaluation.ipynb")
print("wrote notebooks/47_drive_cycle_evaluation.ipynb")
