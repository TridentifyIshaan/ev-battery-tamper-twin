"""Generate notebooks/27_cross_cell_consistency.ipynb (runs locally on the real-data bundles)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Cross-Cell Consistency Baseline on a Simulated String

In a series string every cell carries the same current and an independent sensor reads the pack voltage, so the simplest practical defences compare cells with each other. This notebook builds a **simulated string from real HUST cells** and compares those defences with the per-cell open-loop twin:

* **Neighbour deviation.** Each cell's voltage minus the median of the other cells, scored against its own history.
* **String sum.** Pack voltage (independent sensor, white noise, 10 mV by default; 0 and 50 mV as sensitivity) minus the sum of the cell voltages.
* **Per-cell twin** (Notebook 19 score, onset-free, charge offset not aligned) and the **SoC check** (Notebook 23), each scored per cell and reduced to the largest cell score of the string.
* **Consistency (either check)**: alarm if the neighbour or the string-sum score exceeds its own threshold.

**The string is synthetic.** Its cells come from separate laboratory tests and were never connected in series. Cells of one HUST protocol group share the first stage of the charge profile (about 5.5 A for roughly nine minutes) but not the later stages, so each string cycle is cut to the prefix in which every member's current stays within 0.1 A of the median current (the string current); the string window is that prefix, at least 300 s. Every detector sees only this window, and every reference statistic (median and MAD of the residual, the SoC-check lookup) comes from the same window of the two previous cycles. Strings have 6 cells from one protocol group: the cells of that group that are test cells (the only cells ever attacked) plus the non-test cells of the group closest in cycle life.

**Attacks.** Cell-scope (one cell's voltage channel; one target at a time): voltage bias 25 and 50 mV, 50 mV drift, voltage freeze. Pack-scope (the shared current sensor, hence every cell): current gain 2, 5, 10 %, current offset 2 %, and the coordinated attack (current gain with every cell's voltage shifted by its own R0 times the current error) in two variants: pack-voltage sensor independent (untouched), or the pack-voltage frame rewritten consistently as well. Onsets: 30 % of the window, from the first sample, at a random point.

**Protocol.** Main: the consecutive-cycle bundle (`real_bundle_runs`, six runs of ten consecutive cycles per cell; a string cycle uses the same run of every member, history = the two previous cycles of the run), where genuine ageing between history and evaluated cycle is small, which is fair to the consistency checks. Sensitivity: the stored-cycle bundle (`real_bundle`), where successive stored cycles are far apart in life. Thresholds give 1 % false alarms on clean cycles of validation strings, built from protocol groups that contain no test cell (sliding windows of 6 cells over the group sorted by cycle life); test strings are scored once.

**Fused string detector** (faculty review of Draft 11, comment 4): the per-cell twin, the SoC check, the string sum and the neighbour deviation under **one** 1 % false-alarm budget for their union, calibrated on the clean validation strings exactly as the per-cell fused detector of Notebook 45 (`fused.calibrate`); and the same without the two string components, to show what the string adds."""),
code("""import sys, os, time, json, warnings, collections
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
from battery_loader import string_check as sc
from battery_loader.detect import roc_auc, threshold_at_fpr
from battery_loader.fused import calibrate
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_string"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
N_CELLS = 6
MAIN = Path(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
STORED = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))

def setup(path, consecutive):
    b = load_bundle(path)
    audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
    ok = audit[(audit.dataset == "HUST")]
    if consecutive:
        ok = ok[ok.runs_strictly_consecutive == True]
    life = ok["cycles"].to_dict()
    groups = collections.defaultdict(list)
    for s in ("train", "val", "test"):
        for c in b.manifest["splits"].get(s, []):
            if c in ok.index:
                groups[c.split("/")[1].split("-")[0]].append(c)
    test = [c for c in b.manifest["splits"]["test"] if c in ok.index]
    runs = sorted(b.streams["run"].unique()) if consecutive else [None]
    return b, life, groups, test, runs
b, life, groups, test, runs = setup(MAIN, True)
test_strings = sc.pick_members(groups, life, test, N_CELLS)
val_groups = sorted(g for g in groups if not any(c in test for c in groups[g]))
val_strings = [(f"v{g}.{k}", m) for g in val_groups for k, m in enumerate(sc.sliding_members(groups[g], life, N_CELLS))]
print(f"main bundle: {len(test_strings)} test strings (groups {[g for g, _, _ in test_strings]}), "
      f"{len(val_strings)} validation strings (groups {val_groups}), runs {runs}, {N_JOBS} workers")"""),
md("## 1. Validation: clean string cycles, thresholds at 1 % false alarms"),
code("""def run_units(bundle, units, **kw):
    # units: (string_id, members, targets, run); the stream subset of each string is sliced once
    cache = {sid: bundle.streams[bundle.streams.cell.isin(m)] for sid, m, _, _ in units}
    parts = Parallel(n_jobs=N_JOBS)(delayed(sc.evaluate_string)(cache[sid], m, t, string_id=sid, run=r,
                                                                  twin_kw=TWIN_KW, **kw) for sid, m, t, r in units)
    return pd.DataFrame([row for p in parts for row in p])
t0 = time.time()
val = run_units(b, [(sid, m, [], r) for sid, m in val_strings for r in runs], attacks=[], modes=(), max_eval_cycles=None)
DET = ["twin", "soc_check", "neighbour", "string_sum", "string_sum@0mV", "string_sum@50mV"]
THR = {d: threshold_at_fpr(val[d], 0.01) for d in DET}
FUSE = {"fused": calibrate(val, ("twin", "soc_check", "string_sum", "neighbour"), 0.01),
        "fused, per-cell only": calibrate(val, ("twin", "soc_check"), 0.01)}
print("fused union FPR on validation:", {k: round(d.union_fpr, 4) for k, d in FUSE.items()})
print(f"validation: {val.string.nunique()} strings, {len(val)} clean string cycles, mean window {val.window_s.mean():.0f} s "
      f"({time.time() - t0:.0f} s)")
print({k: round(v, 3) for k, v in THR.items()})"""),
md("## 2. Held-out test strings (scored once)"),
code("""t0 = time.time()
test_df = run_units(b, [(f"t{g}", m, t, r) for g, m, t in test_strings for r in runs], max_eval_cycles=None)
test_df.to_parquet(OUT_DIR / "string_test_scores.parquet", index=False)
print(f"✓ {test_df.string.nunique()} test strings, {len(test_df):,} rows, {test_df[test_df['mode'] == 'clean'].shape[0]} clean cycles, "
      f"mean window {test_df.window_s.mean():.0f} s ({time.time() - t0:.0f} s)")"""),
md("## 3. Summary: AUC and detection at the 1 % validation threshold"),
code("""def summarise(df, thr, fuse=None):
    df = df.copy()
    df["consistency"] = np.maximum(df.neighbour / thr["neighbour"], df.string_sum / thr["string_sum"])
    thr = {**thr, "consistency": 1.0}
    dets = ["twin", "soc_check", "neighbour", "string_sum", "consistency"]
    alarm = {d: df[d] > thr[d] for d in dets + ["string_sum@0mV", "string_sum@50mV"]}
    for name, det in (fuse or {}).items():
        df[name] = det.score(df); alarm[name] = pd.Series(det.alarm(df), index=df.index); dets.append(name)
    clean = df[df["mode"] == "clean"]
    every = dets + ["string_sum@0mV", "string_sum@50mV"]
    rows = []
    for (mode, a, m), g in df[df["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
        for d in every:
            rows.append({"mode": mode, "attack": a, "magnitude": m, "detector": d,
                         "auc": roc_auc(clean[d], g[d]), "rate": float(alarm[d].loc[g.index].mean())})
    fa = {d: float(alarm[d].loc[clean.index].mean()) for d in every}
    return pd.DataFrame(rows), fa, dets
res, fa, DETS = summarise(test_df, THR, FUSE)
res.to_csv(OUT_DIR / "string_test_detection.csv", index=False)
mean_auc = res[res.detector.isin(DETS)].groupby(["attack", "magnitude", "detector"]).auc.mean().unstack("detector")[DETS].round(2)
mean_rate = res[res.detector.isin(DETS)].groupby(["attack", "magnitude", "detector"]).rate.mean().unstack("detector")[DETS].round(2)
start_auc = res[(res["mode"] == "start") & res.detector.isin(DETS)].groupby(["attack", "magnitude", "detector"]).auc.mean().unstack("detector")[DETS].round(2)
mean_auc.to_csv(OUT_DIR / "string_mean_auc.csv"); mean_rate.to_csv(OUT_DIR / "string_mean_detection_rate.csv")
print("clean test false alarms at the 1 % validation thresholds:", {k: round(v, 3) for k, v in fa.items()})
print(); print("mean AUC over the three onsets:"); print(mean_auc.to_string())
print(); print("detection rate at the 1 % threshold, mean over onsets:"); print(mean_rate.to_string())
sens = res[res.detector.str.startswith("string_sum")].groupby(["attack", "magnitude", "detector"]).auc.mean().unstack("detector").round(2)
sens.to_csv(OUT_DIR / "string_sum_noise_sensitivity.csv"); print(); print("string sum, pack-sensor noise 0 / 10 / 50 mV (AUC):"); print(sens.to_string())
cur = test_df[test_df["mode"] == "clean"]
print(); print(f"window {cur.window_s.min():.0f} to {cur.window_s.max():.0f} s (median {cur.window_s.median():.0f}); "
      f"{len(cur)} clean test string cycles")"""),
code("""fig, ax = plt.subplots(figsize=(13, 4.8))
keys = list(mean_auc.index); x = np.arange(len(keys)); w = 0.8 / len(DETS)
labels = {"twin": "per-cell twin", "soc_check": "SoC check", "neighbour": "neighbour deviation",
          "string_sum": "string sum", "consistency": "neighbour or string sum", "fused": "fused (all four, one budget)",
          "fused, per-cell only": "fused (twin + SoC check)"}
for k, d in enumerate(DETS):
    ax.bar(x + (k - (len(DETS) - 1) / 2) * w, mean_auc[d].values, w, label=labels[d])
ax.axhline(0.5, color="0.5", lw=0.8)
ax.set_xticks(x, [f"{a.replace('coordinated_pct, ', 'coord., ').replace('_', ' ')} {m:g}" for a, m in keys], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("AUC (mean over onsets)"); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
plt.tight_layout(); plt.savefig(OUT_DIR / "string_auc.png", dpi=150); plt.close()
display(Image(OUT_DIR / "string_auc.png"))"""),
md("## 4. Sensitivity: stored cycles spread over the cells' lives"),
code("""t0 = time.time()
b2, life2, groups2, test2, _ = setup(STORED, False)
ts2 = sc.pick_members(groups2, life2, test2, N_CELLS)
vg2 = sorted(g for g in groups2 if not any(c in test2 for c in groups2[g]))
vs2 = [(f"v{g}.{k}", m) for g in vg2 for k, m in enumerate(sc.sliding_members(groups2[g], life2, N_CELLS))]
val2 = run_units(b2, [(sid, m, [], None) for sid, m in vs2], attacks=[], modes=(), max_eval_cycles=None)
THR2 = {d: threshold_at_fpr(val2[d], 0.01) for d in DET}
FUSE2 = {"fused": calibrate(val2, ("twin", "soc_check", "string_sum", "neighbour"), 0.01),
         "fused, per-cell only": calibrate(val2, ("twin", "soc_check"), 0.01)}
test2_df = run_units(b2, [(f"t{g}", m, t, None) for g, m, t in ts2], max_eval_cycles=None)
res2, fa2, _ = summarise(test2_df, THR2, FUSE2)
res2.to_csv(OUT_DIR / "string_stored_test_detection.csv", index=False)
mean2 = res2[res2.detector.isin(DETS)].groupby(["attack", "magnitude", "detector"]).auc.mean().unstack("detector")[DETS].round(2)
mean2.to_csv(OUT_DIR / "string_stored_mean_auc.csv")
print(f"stored cycles: {len(ts2)} test strings, {len(val2)} clean validation cycles, "
      f"{(test2_df['mode'] == 'clean').sum()} clean test cycles ({time.time() - t0:.0f} s)")
print("clean test false alarms:", {k: round(v, 3) for k, v in fa2.items()})
print(mean2.to_string())"""),
md("## 5. Report"),
code("""(OUT_DIR / "string_config.json").write_text(json.dumps({"n_cells": N_CELLS, "thresholds_main": THR, "thresholds_stored": THR2,
    "validation_groups": val_groups, "test_groups": [g for g, _, _ in test_strings], "pack_noise_mV": [10, 0, 50],
    "window_tol_A": 0.1, "window_min_s": 300,
    "clean_false_alarms_main": fa, "clean_false_alarms_stored": fa2,
    "n_clean_test_cycles_main": int((test_df["mode"] == "clean").sum()), "n_clean_val_cycles_main": int(len(val)),
    "n_test_cases_main": int(len(test_df)), "window_s_median": float(cur.window_s.median())}))
(OUT_DIR / "string_report.md").write_text("\\n".join([
    "# Cross-cell consistency baseline on a simulated string (Notebook 27)", "",
    "Strings of 6 real HUST cells of one protocol group (synthetic: the cells were never connected in series), cut to the",
    "prefix of the cycle with identical current. Thresholds at 1 % false alarms on clean validation strings.", "",
    f"Test strings: {len(test_strings)} (groups {[g for g, _, _ in test_strings]}); validation groups {val_groups}.", "",
    "## Main (consecutive-cycle bundle): clean false alarms at the validation thresholds", "```",
    json.dumps({k: round(v, 3) for k, v in fa.items()}), "```", "",
    "## Main: mean AUC over the three onsets", "```", mean_auc.to_string(), "```", "",
    "## Main: detection rate at the 1 % threshold, mean over onsets", "```", mean_rate.to_string(), "```", "",
    "## Main: AUC with the attack from the first sample", "```", start_auc.to_string(), "```", "",
    "## Main: string-sum AUC against pack-sensor noise (0, 10, 50 mV)", "```", sens.to_string(), "```", "",
    "## Sensitivity (stored cycles spread over life): mean AUC", "```", mean2.to_string(), "```", "",
    "Clean false alarms (stored cycles): " + json.dumps({k: round(v, 3) for k, v in fa2.items()})]))
print("✓ report:", OUT_DIR / "string_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "27_cross_cell_consistency.ipynb")
print("wrote notebooks/27_cross_cell_consistency.ipynb")
