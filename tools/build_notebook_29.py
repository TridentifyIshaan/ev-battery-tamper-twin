"""Generate notebooks/29_more_cycles_and_drive_profile.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# More Cycles per Cell and a Drive-Like Dataset

Two questions raised on the detection results:

1. **How many cycles?** The onset-free detection of Notebook 19 scores 25 stored cycles per cell (about 195 HUST and 56 XJTU cycles). Here the same detectors and attacks are scored on the consecutive-cycle bundle: six runs of ten consecutive cycles per cell, each run its own sequence with the history taken from its own two previous cycles, which gives up to eight evaluated cycles per run and about three times as many cycles per cell. Thresholds (1 % false alarms on clean validation cycles) are set per dataset on validation cells; test cells are scored once.
2. **Another timed dataset, with a drive-like load.** XJTU Batch-5 (`XJTU/RW_battery-*`) has eight cells with a random-walk current (between about -8 and +2 A) and a recorded clock; these are the corpus's attack substrate (Tier F). They are split by cell into two folds of four (seeded by cell name); each fold's thresholds come from the other fold's clean cycles, so every cell is scored once with thresholds from cells it was not part of. The cells are tiny in number, so the result is indicative only. The SoH estimator needs deep-discharge cycles; the notebook reports whether these cells have any.

Attacks: voltage bias 15, 25, 50 mV; drift 50 mV; current gain 2, 5, 10 %; offset 1, 2 %; freeze; coordinated 5, 10 %, with the four onsets of Notebook 19 (30 % of the cycle, first sample, random point, earlier cycle). Detectors: the onset-free twin, the default EKF, the ARX predictor and the range check."""),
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
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_more_cycles"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
KEY = [(a, m) for a, ms in ATT.items() for m in ms]
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, ds):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and c.startswith(ds + "/") and not c.startswith("XJTU/RW_")]
def _one(stream, cell, attacks, modes):
    out = []
    for r, part in stream.groupby("run"):
        rows = evaluate_cell_blind(part, cell, attacks=attacks, modes=modes, twin_kw=TWIN_KW, aligns=("none",), ekf=True)
        out += [{**row, "run": int(r)} for row in rows]
    return out
def run(cell_list, attacks=ATT, modes=ONSET_MODES):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c, attacks, modes) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])
DETS = {"twin": "twin_none", "ekf": "ekf", "arx": "arx", "limits": "limits"}
def thresholds(clean):
    return {k: threshold_at_fpr(clean[col], 0.01) for k, col in DETS.items()}
def summarise(df, thr_by_ds):
    rows = []
    for ds, g in df.groupby("dataset"):
        cl = g[g["mode"] == "clean"]
        for k, col in DETS.items():
            rows.append({"dataset": ds, "detector": k, "mode": "clean", "attack": "clean", "magnitude": 0.0, "auc": np.nan,
                         "rate": float((cl[col] > thr_by_ds[ds][k]).mean()), "n": len(cl)})
            for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
                rows.append({"dataset": ds, "detector": k, "mode": mode, "attack": a, "magnitude": m,
                             "auc": roc_auc(cl[col], gg[col]), "rate": float((gg[col] > thr_by_ds[ds][k]).mean()), "n": len(gg)})
    return pd.DataFrame(rows)
print({ds: {s: len(cells(s, ds)) for s in ("train", "val", "test")} for ds in ("HUST", "XJTU")}, f"{N_JOBS} workers")"""),
md("## 1. Validation: thresholds from clean cycles"),
code("""t0 = time.time()
val = pd.concat([run(cells("val", ds), attacks={}, modes=()) for ds in ("HUST", "XJTU")])
THR = {ds: thresholds(g[g["mode"] == "clean"]) for ds, g in val.groupby("dataset")}
print(f"validation: {val.cell.nunique()} cells, {len(val)} clean cycles ({time.time() - t0:.0f} s)")
print({ds: {k: round(v, 1) for k, v in t.items()} for ds, t in THR.items()})"""),
md("## 2. Test cells (scored once)"),
code("""t0 = time.time()
test = pd.concat([run(cells("test", ds)) for ds in ("HUST", "XJTU")])
test.to_parquet(OUT_DIR / "more_cycles_test_scores.parquet", index=False)
cnt = test[test["mode"] == "clean"].groupby("dataset").agg(cells=("cell", "nunique"), cycles=("cycle", "size"))
print(f"✓ {len(test):,} rows ({time.time() - t0:.0f} s)"); print(cnt.to_string())
res = summarise(test, THR)
res.to_csv(OUT_DIR / "more_cycles_detection.csv", index=False)
key = res[res.attack != "clean"].set_index(["attack", "magnitude"]).loc[KEY].reset_index()
mean = key.groupby(["dataset", "detector", "mode"]).auc.mean().unstack("mode")[list(ONSET_MODES)].round(3)
fa = res[res.attack == "clean"].pivot(index="detector", columns="dataset", values="rate").round(3)
start = key[key["mode"] == "start"].pivot_table(index=["dataset", "attack", "magnitude"], columns="detector", values="auc").round(2)
mean.to_csv(OUT_DIR / "more_cycles_mean_auc.csv"); start.to_csv(OUT_DIR / "more_cycles_start_auc.csv"); cnt.to_csv(OUT_DIR / "more_cycles_counts.csv")
print(); print("mean AUC over the key settings, by onset:"); print(mean.to_string())
print(); print("clean false alarms at the validation thresholds:"); print(fa.to_string())
print(); print("AUC with the attack from the first sample:"); print(start.to_string())"""),
md("## 3. Random-walk cells (XJTU Batch-5): another timed dataset, drive-like load"),
code("""rw = sorted(c for c in b.streams.cell.unique() if c.startswith("XJTU/RW_"))
folds = [rw[0::2], rw[1::2]]
cyc_rw = b.cycles[b.cycles.cell.isin(rw)]
print("RW cells:", len(rw), "| cycles table: complete cycles", int(cyc_rw.complete.sum()), "of", len(cyc_rw),
      "| capacity available:", int(cyc_rw.capacity.notna().sum()))
t0 = time.time()
rw_df = run(rw)
rw_df.to_parquet(OUT_DIR / "randomwalk_scores.parquet", index=False)
print(f"✓ {len(rw_df):,} rows ({time.time() - t0:.0f} s); median twin fit error {rw_df[rw_df['mode'] == 'clean'].fit_rmse_mV.median():.1f} mV; "
      f"clean cycles per cell {rw_df[rw_df['mode'] == 'clean'].groupby('cell').size().to_dict()}")
parts = []
for k in (0, 1):
    held, other = folds[k], folds[1 - k]
    thr = thresholds(rw_df[rw_df.cell.isin(other) & (rw_df["mode"] == "clean")])
    d = summarise(rw_df[rw_df.cell.isin(held)].assign(dataset="XJTU RW"), {"XJTU RW": thr}); d["fold"] = k
    parts.append(d)
# pooled AUC: scores of the two folds standardised by their own fold's threshold so that one AUC is meaningful
pool = []
for k in (0, 1):
    held, other = folds[k], folds[1 - k]
    thr = thresholds(rw_df[rw_df.cell.isin(other) & (rw_df["mode"] == "clean")])
    g = rw_df[rw_df.cell.isin(held)].copy()
    for name, col in DETS.items():
        g[col] = g[col] / max(thr[name], 1e-9)
    pool.append(g)
pool = pd.concat(pool)
unit = {k: 1.0 for k in DETS}
rwres = summarise(pool.assign(dataset="XJTU RW"), {"XJTU RW": unit})
rwres.to_csv(OUT_DIR / "randomwalk_detection.csv", index=False)
rkey = rwres[rwres.attack != "clean"].set_index(["attack", "magnitude"]).loc[KEY].reset_index()
rmean = rkey.groupby(["detector", "mode"]).auc.mean().unstack("mode")[list(ONSET_MODES)].round(3)
rfa = rwres[rwres.attack == "clean"].set_index("detector").rate.round(3)
rstart = rkey[rkey["mode"] == "start"].pivot_table(index=["attack", "magnitude"], columns="detector", values="auc").round(2)
rmean.to_csv(OUT_DIR / "randomwalk_mean_auc.csv"); rfa.to_csv(OUT_DIR / "randomwalk_false_alarms.csv"); rstart.to_csv(OUT_DIR / "randomwalk_start_auc.csv")
print(); print("random-walk cells: mean AUC by onset"); print(rmean.to_string())
print("clean false alarms (thresholds from the other fold):", rfa.to_dict())
print(); print(rstart.to_string())"""),
md("## 4. Report"),
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, (title, df_) in zip(axes, [("HUST (consecutive cycles)", mean.loc["HUST"]), ("XJTU (consecutive cycles)", mean.loc["XJTU"]), ("XJTU random-walk cells", rmean)]):
    df_.T.plot(ax=ax, marker="o"); ax.axhline(0.5, color="0.6", lw=0.8); ax.set_title(title); ax.grid(alpha=0.3); ax.set_xlabel("attack onset")
axes[0].set_ylabel("mean AUC over the key settings")
plt.tight_layout(); plt.savefig(OUT_DIR / "more_cycles.png", dpi=150); plt.close()
display(Image(OUT_DIR / "more_cycles.png"))
(OUT_DIR / "more_cycles_config.json").write_text(json.dumps({"thresholds": THR, "rw_cells": rw, "rw_folds": folds,
    "rw_complete_cycles": int(cyc_rw.complete.sum()), "rw_cycles": int(len(cyc_rw))}))
(OUT_DIR / "more_cycles_report.md").write_text("\\n".join([
    "# More cycles per cell and a drive-like dataset (Notebook 29)", "",
    "## Cycle counts (clean test cycles)", "```", cnt.to_string(), "```", "",
    "## Consecutive-cycle bundle: mean AUC over the key settings", "```", mean.to_string(), "```", "",
    "## Clean false alarms at the validation thresholds", "```", fa.to_string(), "```", "",
    "## AUC with the attack from the first sample", "```", start.to_string(), "```", "",
    "## XJTU random-walk cells (8 cells, two folds): mean AUC by onset", "```", rmean.to_string(), "```", "",
    "Clean false alarms: " + json.dumps(rfa.to_dict()), "", "```", rstart.to_string(), "```", "",
    f"RW cells: {len(rw)}; complete cycles {int(cyc_rw.complete.sum())} of {len(cyc_rw)}; capacity values {int(cyc_rw.capacity.notna().sum())}."]))
print("✓ report:", OUT_DIR / "more_cycles_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "29_more_cycles_and_drive_profile.ipynb")
print("wrote notebooks/29_more_cycles_and_drive_profile.ipynb")
