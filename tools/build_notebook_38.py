"""Generate notebooks/38_xjtu_twin_variants.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# More Twin Variants for the XJTU Knee

Notebook 22 gave the twin extra OCV knots near the cut-off voltages and a voltage-edge mask, which lifted XJTU only to AUC 0.61 to 0.69 and raised false alarms. The faculty asked whether a non-linear remedy lets XJTU recover. This notebook tries the other twin options the code already has, alone and together with the knee fix, and chooses on **XJTU validation cells only**:

* **R0(q):** a charge-dependent ohmic resistance (`soc_resistance`);
* **anchored at the end of the cycle:** charge counted from the end of the cycle (`anchor_full`), which puts the end-of-discharge knee at the same charge in every cycle;
* **extra RC branches:** a slow branch (1200 s), and a fast and a slow one;
* **hysteresis:** separate charge and discharge branches of the OCV curve;
* **40 knots with R0(q)** and a **stronger ridge** penalty.

The score is the onset-free twin score of Notebook 19 (attack at 30 % of the cycle, from the first sample, at a random point); the variant with the highest mean validation AUC is thresholded at 1 % false alarms on the validation cells' clean cycles and scored **once** on the XJTU test cells and on the Tier C cells (false alarms). HUST is scored with the chosen variant as well, to show what it costs there."""),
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
OUT_DIR = OUTPUTS / "m1_xjtu_variants"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
BASE_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
audit = pd.DataFrame(b.manifest["audit"])
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
def cells(split, datasets=("XJTU",)):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and (datasets is None or c.split("/")[0] in datasets) and c in STREAM_CELLS]
def run(cell_list, kw, edge_frac, **extra):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_blind)(groups[c], c, twin_kw={**BASE_KW, **kw}, max_eval_cycles=15, ekf=False,
                                                                 edge_frac=edge_frac, **extra) for c in cell_list)
    df = pd.DataFrame([r for p in parts for r in p]); df["twin"] = df["twin_none"]; return df
def mean_auc(df):
    cl = df[df["mode"] == "clean"]
    return float(np.mean([roc_auc(cl.twin, g.twin) for _, g in df[df["mode"] != "clean"].groupby(["mode", "attack", "magnitude"])]))
KNEE = {"edge_knots": 8, "edge_width": 0.2}
VARIANTS = {
    "current twin": ({}, 0.0),
    "knee fix (Notebook 22)": (KNEE, 0.1),
    "R0(q)": ({"soc_resistance": True}, 0.0),
    "R0(q) + knee fix": ({"soc_resistance": True, **KNEE}, 0.1),
    "anchored at end of cycle": ({"anchor_full": True}, 0.0),
    "anchored + knee fix": ({"anchor_full": True, **KNEE}, 0.1),
    "slow RC (30, 60, 300, 1200 s)": ({"taus": (30.0, 60.0, 300.0, 1200.0)}, 0.0),
    "fast + slow RC": ({"taus": (3.0, 10.0, 60.0, 300.0, 1200.0)}, 0.0),
    "slow RC + knee fix": ({"taus": (30.0, 60.0, 300.0, 1200.0), **KNEE}, 0.1),
    "hysteresis": ({"hysteresis": True}, 0.0),
    "40 knots + R0(q)": ({"n_knots": 40, "soc_resistance": True}, 0.0),
    "ridge 1e-2": ({"ridge": 1e-2}, 0.0),
    "R0(q) + slow RC + knee fix": ({"soc_resistance": True, "taus": (30.0, 60.0, 300.0, 1200.0), **KNEE}, 0.1),
}
print({s: len(cells(s)) for s in ("train", "val", "test")}, "XJTU cells")"""),
md("## 1. Validation (XJTU): choose the variant"),
code("""t0 = time.time(); rows = []
for name, (kw, ef) in VARIANTS.items():
    try:
        d = run(cells("val"), kw, ef, modes=("fixed30", "start", "random"))
        rows.append({"variant": name, "val_auc": mean_auc(d), "fit_rmse_mV": float(d.drop_duplicates(["cell", "cycle"]).fit_rmse_mV.median())})
    except Exception as e:
        rows.append({"variant": name, "val_auc": np.nan, "fit_rmse_mV": np.nan}); print("failed:", name, repr(e)[:100])
sweep = pd.DataFrame(rows).sort_values("val_auc", ascending=False); sweep.to_csv(OUT_DIR / "xjtu_variant_sweep.csv", index=False)
CHOSEN = sweep.iloc[0].variant; KW, EDGE = VARIANTS[CHOSEN]
print(sweep.round(3).to_string(index=False)); print("chosen:", CHOSEN, f"({time.time() - t0:.0f} s)")"""),
md("## 2. Test cells (scored once), Tier C false alarms, HUST cost"),
code("""res = {}
for label, (kw, ef) in {"current twin": VARIANTS["current twin"], "knee fix (Notebook 22)": VARIANTS["knee fix (Notebook 22)"], f"chosen: {CHOSEN}": (KW, EDGE)}.items():
    val = run(cells("val"), kw, ef); thr = threshold_at_fpr(val[val["mode"] == "clean"].twin, 0.01)
    test = run(cells("test"), kw, ef)
    ctrl = run(cells("control", None), kw, ef, attacks={}, modes=())
    hv = run(cells("val", ("HUST",)), kw, ef, modes=("fixed30", "start", "random")); ht = run(cells("test", ("HUST",)), kw, ef, modes=("fixed30", "start", "random"))
    hthr = threshold_at_fpr(run(cells("val", ("HUST",)), kw, ef, attacks={}, modes=()).twin, 0.01)
    cl = test[test["mode"] == "clean"]
    auc = {m: float(np.mean([roc_auc(cl.twin, g.twin) for (mo, a, mg), g in test[test["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]) if mo == m])) for m in ("fixed30", "start", "random")}
    hcl = ht[ht["mode"] == "clean"]
    hauc = float(np.mean([roc_auc(hcl.twin, g.twin) for _, g in ht[ht["mode"] != "clean"].groupby(["mode", "attack", "magnitude"])]))
    res[label] = {"xjtu_auc_30pct": auc["fixed30"], "xjtu_auc_start": auc["start"], "xjtu_auc_random": auc["random"], "xjtu_clean_fa": float((cl.twin > thr).mean()),
                  "tier_c_fa_strict": float((ctrl.twin > thr).mean()), "xjtu_fit_rmse_mV": float(test.drop_duplicates(["cell", "cycle"]).fit_rmse_mV.median()),
                  "hust_mean_auc": hauc, "hust_clean_fa": float((hcl.twin > hthr).mean())}
    print(label, {k: round(v, 3) for k, v in res[label].items()})
out = pd.DataFrame(res).T; out.to_csv(OUT_DIR / "xjtu_variants_test.csv")
(OUT_DIR / "xjtu_variants_config.json").write_text(json.dumps({"chosen": CHOSEN, "kw": KW, "edge_frac": EDGE}))
(OUT_DIR / "xjtu_variants_report.md").write_text("\\n".join(["# More twin variants for the XJTU knee (Notebook 38)", "", "## Validation sweep (mean AUC, XJTU validation cells)", "```", sweep.round(3).to_string(index=False), "```", "", f"Chosen on validation: **{CHOSEN}**.", "", "## Test (XJTU test cells, Tier C control, HUST)", "```", out.round(3).to_string(), "```"]))
print("report written")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "38_xjtu_twin_variants.ipynb")
print("wrote notebooks/38_xjtu_twin_variants.ipynb")
