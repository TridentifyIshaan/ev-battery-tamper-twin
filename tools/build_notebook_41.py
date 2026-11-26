"""Generate notebooks/41_r0_constraint.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# A Positive, Regularised Ohmic Term in the Twin

Faculty review of Draft 11: the fitted ohmic resistance R0 is unstable (on the Tier C cells it reached 4 to 39 times its first fit at the 95th percentile, and in Notebook 31 the fitted value was negative on 37 % of RWTH cycles, which the earlier `abs()` hid). The review asked for R0 to be constrained to be positive and regularised towards its previous value, and for a report of whether this changes false alarms or XJTU performance.

Variants of `fit_twin` (all other settings as the reported twin):

* **base**: the reported twin (no constraint);
* **bound**: R0 ≥ 0 (if the unconstrained optimum is negative, R0 is held at 0 and the rest refitted; exact for this convex problem);
* **bound + prior w**: also pulls R0 towards the previous fit's R0 on the same run, with strength w times the data's own weight on the R0 column (w = 0.1, 1, 10).

Protocol (the new primary protocol of the review): onset-free history reference, runs of ten consecutive cycles, twin refitted on the two previous cycles of the run. Thresholds at 1 % false alarms on clean validation cycles, set per variant. **The variant is chosen on validation cells only** (mean AUC over the key settings and onset modes, HUST and XJTU together; a variant must not lower either dataset's validation AUC by more than 0.005 to be preferred over base). Test cells and the Tier C cells are then scored once for every variant, so the effect of the choice is visible."""),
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
OUT_DIR = OUTPUTS / "m1_r0_constraint"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
BASE_KW = {k: v for k, v in json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"].items()
           if not k.startswith("r0_")}   # the twin before the R0 settings this notebook compares
VARIANTS = {"base": {}, "bound": {"r0_min": 0.0},
            "bound+prior 0.1": {"r0_min": 0.0, "r0_weight": 0.1},
            "bound+prior 1": {"r0_min": 0.0, "r0_weight": 1.0},
            "bound+prior 10": {"r0_min": 0.0, "r0_weight": 10.0}}
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, ds=None):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and (ds is None or c.startswith(ds + "/"))
            and not c.startswith("XJTU/RW_")]
def _one(stream, cell, attacks, modes):
    out = []
    for r, part in stream.groupby("run"):
        for name, extra in VARIANTS.items():
            rows = evaluate_cell_blind(part, cell, attacks=attacks, modes=modes, twin_kw={**BASE_KW, **extra},
                                       aligns=("none",), ekf=False)
            out += [{**row, "run": int(r), "variant": name} for row in rows]
    return out
def run(cell_list, attacks=ATT, modes=ONSET_MODES):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c, attacks, modes) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])
def mean_auc(df):
    out = {}
    for (v, ds), g in df.groupby(["variant", "dataset"]):
        cl = g[g["mode"] == "clean"].twin_none
        out[(v, ds)] = float(np.mean([roc_auc(cl, gg.twin_none) for _, gg in g[g["mode"] != "clean"].groupby(["mode", "attack", "magnitude"])]))
    return pd.Series(out).unstack()
print({s: {ds: len(cells(s, ds)) for ds in ("HUST", "XJTU")} for s in ("val", "test")}, "control:", len(cells("control")), f"{N_JOBS} workers")"""),
md("## 1. Validation: thresholds and the choice of variant"),
code("""t0 = time.time()
val = run(cells("val", "HUST") + cells("val", "XJTU"))
val.to_parquet(OUT_DIR / "r0_val_scores.parquet", index=False)
THR = {(v, ds): threshold_at_fpr(g[g["mode"] == "clean"].twin_none, 0.01) for (v, ds), g in val.groupby(["variant", "dataset"])}
val_auc = mean_auc(val)
ok = (val_auc.sub(val_auc.loc["base"], axis=1) >= -0.005).all(axis=1)
score = val_auc.mean(axis=1).where(ok)
CHOSEN = str(score.idxmax()) if score.notna().any() else "base"
print(f"validation ({time.time() - t0:.0f} s): mean AUC over key settings and onset modes"); print(val_auc.round(3).to_string())
print("chosen on validation:", CHOSEN)"""),
md("## 2. Test cells and Tier C (scored once, every variant)"),
code("""t0 = time.time()
test = run(cells("test", "HUST") + cells("test", "XJTU"))
ctrl = run(cells("control"), attacks={}, modes=())
test.to_parquet(OUT_DIR / "r0_test_scores.parquet", index=False); ctrl.to_parquet(OUT_DIR / "r0_tier_c_scores.parquet", index=False)
print(f"test and Tier C scored ({time.time() - t0:.0f} s)")
test_auc = mean_auc(test)
start_auc = mean_auc(test[test["mode"].isin(["clean", "start"])])
rows = []
for v in VARIANTS:
    thr_c = max(THR[(v, "HUST")], THR[(v, "XJTU")])
    row = {"variant": v, "chosen": v == CHOSEN}
    for ds in ("HUST", "XJTU"):
        cl = test[(test.variant == v) & (test.dataset == ds) & (test["mode"] == "clean")]
        row[f"{ds} mean AUC"] = test_auc.loc[v, ds]; row[f"{ds} AUC from start"] = start_auc.loc[v, ds]
        row[f"{ds} clean FA"] = float((cl.twin_none > THR[(v, ds)]).mean())
    c = ctrl[ctrl.variant == v]
    row["Tier C FA"] = float((c.twin_none > thr_c).mean())
    for ds, g in c.groupby("dataset"):
        row[f"FA {ds}"] = float((g.twin_none > thr_c).mean())
    rows.append(row)
summary = pd.DataFrame(rows).set_index("variant")
summary.to_csv(OUT_DIR / "r0_summary.csv")
print(summary.round(3).T.to_string())"""),
md("## 3. Stability of the fitted R0"),
code("""allc = pd.concat([test.assign(group=test.dataset), ctrl.assign(group="Tier C " + ctrl.dataset)])
allc = allc[allc["mode"] == "clean"].copy()
first = allc.groupby(["variant", "cell", "run"]).r0_mohm.transform("first")
allc["r0_rel"] = (allc.r0_mohm / first).where(first.abs() > 0.5)   # ratio undefined when the first fit is ~0 (at the bound)
st = allc.groupby(["group", "variant"]).agg(negative_share=("r0_mohm", lambda x: float((x < 0).mean())),
                                             r0_median_mohm=("r0_mohm", "median"),
                                             r0_rel_p95=("r0_rel", lambda x: float(np.nanpercentile(np.abs(x), 95))),
                                             r0_rel_p05=("r0_rel", lambda x: float(np.nanpercentile(x, 5))),
                                             first_fit_near_zero=("r0_rel", lambda x: float(x.isna().mean())))
st.to_csv(OUT_DIR / "r0_stability.csv")
print(st.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
groups = sorted(allc.group.unique()); x = np.arange(len(groups)); w = 0.8 / len(VARIANTS)
for k, v in enumerate(VARIANTS):
    s = st.xs(v, level="variant").reindex(groups)
    axes[0].bar(x + k * w, s.r0_rel_p95, w, label=v); axes[1].bar(x + k * w, s.negative_share, w, label=v)
axes[0].set_yscale("log"); axes[0].set_ylabel("95th percentile of |R0 / first R0 of the run|")
axes[1].set_ylabel("share of fits with R0 < 0")
for ax in axes:
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=8); ax.grid(alpha=0.3, axis="y")
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "r0_stability.png", dpi=150); plt.close(); display(Image(OUT_DIR / "r0_stability.png"))
(OUT_DIR / "r0_config.json").write_text(json.dumps({"variants": VARIANTS, "chosen": CHOSEN,
    "thresholds": {f"{v}/{ds}": t for (v, ds), t in THR.items()}, "validation_mean_auc": val_auc.round(4).to_dict()}, indent=1))
(OUT_DIR / "r0_report.md").write_text("\\n".join([
    "# Positive, regularised R0 (Notebook 41)", "",
    "Consecutive-cycle bundle, onset-free reference, thresholds at 1 % clean false alarms on validation per variant; Tier C threshold the larger of HUST and XJTU.", "",
    f"Chosen on validation: **{CHOSEN}**", "", "## Validation mean AUC", "```", val_auc.round(3).to_string(), "```", "",
    "## Test and Tier C", "```", summary.round(3).T.to_string(), "```", "",
    "## R0 stability (clean cycles)", "```", st.round(3).to_string(), "```"]))
print("✓ report:", OUT_DIR / "r0_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "41_r0_constraint.ipynb")
print("wrote notebooks/41_r0_constraint.ipynb")
