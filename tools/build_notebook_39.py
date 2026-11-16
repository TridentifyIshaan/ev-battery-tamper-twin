"""Generate notebooks/39_detection_on_more_laboratories.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Detection on Four More Laboratories

Detection has been tested on HUST and XJTU only. The faculty asked for at least one more dataset with a time base (RWTH, SNL, CALCE, Oxford). RWTH, SDU, SNL LFP and UL-Purdue have a recorded clock, but they are the Tier C negative control and are never attacked in the main study. This notebook uses them differently and says so:

* the **clean cycles stay the negative control** (their false-alarm rates are those of the main study);
* for **this notebook only**, the attacks of Notebook 19 are applied to **in-memory copies** of their cycles (the stored data are untouched), to test detection on four more laboratories and two more chemistries;
* each dataset's 15 cells are split by cell with a fixed seed into validation cells (the first 7 of a seeded permutation: thresholds at 1 % false alarms on their clean cycles, per dataset) and test cells (the other 8, scored once).

Detectors: the onset-free twin (settings of Notebook 19), the ARX predictor and the voltage range check; the EKF is left out (cost). The attack settings and the four onsets are those of Notebook 29."""),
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
OUT_DIR = OUTPUTS / "m3_more_labs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"])])
DATASETS = ("RWTH", "SDU", "SNL_LFP", "UL_Purdue")
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10), "current_offset_pct": (1, 2),
       "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
KEY = [(a, m) for a, ms in ATT.items() for m in ms]
split = {}
for ds in DATASETS:
    cl = sorted(c for c in b.manifest["splits"]["control"] if c.startswith(ds + "/") and c in timed and c in STREAM_CELLS)
    perm = list(np.random.default_rng(0).permutation(cl)); k = (len(cl) + 1) // 2
    split[ds] = {"val": perm[:k], "test": perm[k:]}
print({ds: {s: len(v) for s, v in d.items()} for ds, d in split.items()})
def _one(stream, cell, attacks, modes):
    try:
        return evaluate_cell_blind(stream, cell, attacks=attacks, modes=modes, twin_kw=TWIN_KW, aligns=("none",), ekf=False)
    except Exception as e:
        print("skipped", cell, repr(e)[:80]); return []
def run(cell_list, attacks=ATT, modes=ONSET_MODES):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c, attacks, modes) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])
DETS = {"twin": "twin_none", "arx": "arx", "limits": "limits"}"""),
code("""t0 = time.time(); rows, counts = [], []
for ds in DATASETS:
    val = run(split[ds]["val"], attacks={}, modes=()); test = run(split[ds]["test"])
    if val.empty or test.empty:
        print(ds, "no usable cycles"); continue
    thr = {k: threshold_at_fpr(val[val["mode"] == "clean"][col], 0.01) for k, col in DETS.items()}
    cl = test[test["mode"] == "clean"]
    counts.append({"dataset": ds, "val_cells": val.cell.nunique(), "val_clean_cycles": int((val["mode"] == "clean").sum()), "test_cells": cl.cell.nunique(), "test_clean_cycles": len(cl),
                   "median_fit_error_mV": float(cl.fit_rmse_mV.median())})
    for k, col in DETS.items():
        rows.append({"dataset": ds, "detector": k, "mode": "clean", "attack": "clean", "magnitude": 0.0, "auc": np.nan, "rate": float((cl[col] > thr[k]).mean())})
        for (mode, a, m), g in test[test["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
            rows.append({"dataset": ds, "detector": k, "mode": mode, "attack": a, "magnitude": m, "auc": roc_auc(cl[col], g[col]), "rate": float((g[col] > thr[k]).mean())})
    print(ds, "done", f"({time.time() - t0:.0f} s)")
det = pd.DataFrame(rows); cnt = pd.DataFrame(counts)
det.to_csv(OUT_DIR / "more_labs_detection.csv", index=False); cnt.to_csv(OUT_DIR / "more_labs_counts.csv", index=False)
key = det[det.attack != "clean"].set_index(["attack", "magnitude"]).loc[KEY].reset_index()
mean = key.groupby(["dataset", "detector", "mode"]).auc.mean().unstack("mode")[list(ONSET_MODES)].round(3)
fa = det[det.attack == "clean"].pivot(index="detector", columns="dataset", values="rate").round(3)
start = key[key["mode"] == "start"].pivot_table(index=["dataset", "attack", "magnitude"], columns="detector", values="auc").round(2)
mean.to_csv(OUT_DIR / "more_labs_mean_auc.csv"); start.to_csv(OUT_DIR / "more_labs_start_auc.csv")
print(cnt.round(1).to_string(index=False)); print(); print(mean.to_string()); print(); print("clean false alarms:"); print(fa.to_string()); print(); print(start.to_string())
(OUT_DIR / "more_labs_report.md").write_text("\\n".join(["# Detection on four more laboratories (Notebook 39)", "", "Tier C cells; the attacks are applied to in-memory copies only; seeded cell split, per-dataset thresholds at 1 % false alarms.", "",
    "## Counts", "```", cnt.round(1).to_string(index=False), "```", "", "## Mean AUC over the key settings by onset", "```", mean.to_string(), "```", "", "## Clean false alarms", "```", fa.to_string(), "```", "",
    "## AUC with the attack from the first sample", "```", start.to_string(), "```"]))
print("report written")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "39_detection_on_more_laboratories.ipynb")
print("wrote notebooks/39_detection_on_more_laboratories.ipynb")
