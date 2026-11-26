"""Generate notebooks/45_fused_detector.ipynb (runs locally on the consecutive-cycle bundle; validation cells only)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# The Fused Open-Loop Detector: Definition on Validation Cells

Faculty review of Draft 11: the proposed twin loses to a baseline in the realistic setting (the SoC check beats it for attacks present from the start, the string sum is best for single-cell voltage attacks, only the repeat check catches replays). The review asks for one fused open-loop detector with a single false-alarm budget of 1 %, presented as *the* proposed detector.

**Definition** (`battery_loader.fused`). Components: the onset-free twin score, the SoC check, and the archive repeat check of Notebook 44 (every earlier cycle of the cell); the string sum is added where a string exists (Notebook 27 setting). Every component threshold is set at a common quantile level of its clean validation scores, with the level chosen so that the **union** of alarms is 1 % on the clean validation cycles. The decision is that union alarm. For ROC curves, the fused score is the largest −log10 tail probability of the components under their clean validation scores, so a component that moves the wrong way under an attack (the repeat distance under a voltage bias) cannot outrank the others.

**This notebook only uses validation cells.** It takes the repeat component fixed from Notebook 44, calibrates one detector per dataset (HUST, XJTU) and one pooled over both for cells without validation cells (Tier C, NASA, CALCE), and freezes the configuration in `outputs/m3_fused/fused_config.json`. Test cells, Tier C and the adaptive attackers are scored once in the Phase 3 rerun.

Protocol: consecutive-cycle bundle, onset-free history reference, twin as reported."""),
code("""import sys, os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.detect import ONSET_MODES, roc_auc, threshold_at_fpr
from battery_loader.fused import calibrate, evaluate_cell_fused
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_fused"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
BUDGET = 0.01
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, ds):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and c.startswith(ds + "/") and not c.startswith("XJTU/RW_")]
val_cells = cells("val", "HUST") + cells("val", "XJTU")
groups = {c: g for c, g in b.streams[b.streams.cell.isin(val_cells)].groupby("cell")}
t0 = time.time()
val = pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_fused)(groups[c], c, ATT, ONSET_MODES, TWIN_KW)
                                                       for c in val_cells) for r in p])
val.to_parquet(OUT_DIR / "fused_val_scores.parquet", index=False)
print(f"{len(val_cells)} validation cells, {len(val)} cases ({time.time() - t0:.0f} s)")"""),
md("""## 1. The repeat component

Fixed from Notebook 44 (validation and test of HUST and XJTU; Tier C false alarms): the absolute archive distance flags every replay at every gap on HUST and XJTU at 1 to 2 % clean false alarms, so it is the repeat component of the HUST and XJTU detectors. Its threshold does not transfer to other chemistries (68 % false alarms on SNL LFP, whose honest cycles differ by about 0.015 mV), so the pooled detector for datasets without validation cells uses the scale-free `repeat_norm`. **This choice was made after seeing Tier C false alarms of the repeat check, so for that component Tier C is not an untouched hold-out**; the twin and SoC-check thresholds were not changed."""),
code("""REPEAT = {"HUST": "repeat_distance", "XJTU": "repeat_distance", "pooled": "repeat_norm"}
for ds, g in val[val["mode"] == "replay"].groupby("dataset"):
    print(ds, "validation replay scores (median):", g[[REPEAT[ds], "repeat_norm"]].median().round(3).to_dict())"""),
md("## 2. Calibrate the union budget"),
code("""COMPS = ("twin", "soc_check", "repeat")
def with_repeat(df, key):
    return df.assign(repeat=df[REPEAT[key]])
dets = {ds: calibrate(with_repeat(g[g["mode"] == "clean"], ds), COMPS, BUDGET) for ds, g in val.groupby("dataset")}
dets["pooled"] = calibrate(with_repeat(val[val["mode"] == "clean"], "pooled"), COMPS, BUDGET)
for k, d in dets.items():
    print(k, "alpha", round(d.alpha, 5), "union FPR", round(d.union_fpr, 4), "component FPR", {c: round(v, 4) for c, v in d.info["component_fpr"].items()})
rows = []
for ds, g in val.groupby("dataset"):
    d = dets[ds]; g = with_repeat(g, ds); g = g.assign(fused=d.score(g))
    clean = g[g["mode"] == "clean"]
    for (mode, a, m), gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
        w = d.which(gg)
        rows.append({"dataset": ds, "mode": mode, "attack": a, "magnitude": m, "auc_fused": roc_auc(clean.fused, gg.fused),
                     "rate_fused": float(d.alarm(gg).mean()), **{f"rate_{c}": float(w[c].mean()) for c in w},
                     **{f"auc_{c}": roc_auc(clean[c], gg[c]) for c in COMPS}})
vt = pd.DataFrame(rows); vt.to_csv(OUT_DIR / "fused_val_detection.csv", index=False)
summ = vt.groupby(["dataset", "attack"])[["auc_fused", "auc_twin", "auc_soc_check", "auc_repeat", "rate_fused"]].mean()
print(summ.round(3).to_string())
print(); print(vt.groupby(["dataset", "mode"])[["auc_fused", "auc_twin", "auc_soc_check"]].mean().round(3).to_string())"""),
code("""cfg = {"budget": BUDGET, "repeat_score": REPEAT, "twin_kw": TWIN_KW,
       "detectors": {k: d.to_dict() for k, d in dets.items()},
       "rule": "per-dataset detector for HUST and XJTU; pooled detector (calibrated on HUST and XJTU validation together) for datasets without validation cells",
       "rebuild": "calibrate() on the clean rows of outputs/m3_fused/fused_val_scores.parquet with the repeat column above reproduces each detector exactly"}
(OUT_DIR / "fused_config.json").write_text(json.dumps(cfg, indent=1))
(OUT_DIR / "fused_val_report.md").write_text("\\n".join([
    "# Fused open-loop detector: definition on validation cells (Notebook 45)", "",
    f"Repeat component: {json.dumps(REPEAT)} (fixed from Notebook 44; see the notebook for the hold-out caveat)", "",
    "## Calibration (1 % union budget on clean validation cycles)", "```",
    "\\n".join(f"{k}: alpha {d.alpha:.5f}, union FPR {d.union_fpr:.4f}, per-component {json.dumps({c: round(v, 4) for c, v in d.info['component_fpr'].items()})}" for k, d in dets.items()),
    "```", "", "## Validation detection by attack (mean over magnitudes and onset modes)", "```", summ.round(3).to_string(), "```"]))
print("✓ config:", OUT_DIR / "fused_config.json")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "45_fused_detector.ipynb")
print("wrote notebooks/45_fused_detector.ipynb")
