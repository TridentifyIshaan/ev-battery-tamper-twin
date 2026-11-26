"""Generate notebooks/14_m3_twin_detection.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# M1 v2 + M3 v2: Per-Cell Physics Twin and Attack Detection (real data)

**Twin.** For every cell, a linear equivalent-circuit model learned from that cell's own trusted cycles predicts terminal voltage from current alone: voltage-vs-charge curve (OCV over Coulomb-counted charge), ohmic and RC polarisation terms. Each evaluation cycle is predicted with the twin fitted on the cell's two previous cycles; the first 30 % of the cycle aligns the starting state of charge.

**Attacks** (applied from 30 % of the cycle onward, on copies of real recordings): voltage bias, slow voltage drift, current gain error, current offset, frozen voltage, and a coordinated current+voltage attack that keeps the ohmic jump consistent.

**Detectors.** `twin` (this work) — residual shift + CUSUM of the twin residual; baselines `ekf` (extended Kalman filter SOC observer with the same twin as measurement model and a windowed χ² test on its innovations — the standard model-based detector), `arx` (one-step-ahead predictor innovations) and `limits` (voltage outside the range seen in history).

**Protocol.** Datasets with real time stamps only (Stanford's interpolated files have none). Twin variant and alarm thresholds (1 % false alarms on clean validation cycles) are chosen on validation cells; test cells are scored once. Tier C genuine-ageing cells measure false alarms on honest degradation."""),
code("""import sys, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.detect import evaluate_cell, roc_auc, threshold_at_fpr, ATTACKS
from battery_loader.twin import fit_twin, cell_cycles
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))   # override only for dry runs
OUT_DIR = Path(os.environ.get("REAL_OUT", repo_root / "outputs")) / "m3_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 15))
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
split_of = {c: s for s, cs in b.manifest["splits"].items() for c in cs}
def cells(split, datasets=None):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and (datasets is None or c.split("/")[0] in datasets)
            and c in set(b.streams.cell)]
DETECTORS = ["twin", "ekf", "arx", "limits", "m3"]   # m3 = twin OR limits (each at its validation threshold)
BASE = ["twin", "ekf", "arx", "limits"]
TIER_V = ["HUST", "XJTU", "Farasis"]
print(f"✓ Bundle v{b.manifest['version']}; timed cells: train {len(cells('train'))}, val {len(cells('val'))}, "
      f"test {len(cells('test'))}, control {len(cells('control'))}")"""),
md("## 1. Validation: twin variant and alarm thresholds"),
code("""def run(cell_list, **kw):
    rows = []
    for c in cell_list:
        rows += evaluate_cell(b.streams, c, max_eval_cycles=MAX_EVAL, ekf=True, **kw)
    df = pd.DataFrame(rows)
    if len(df) and "m3" not in df:
        df["m3"] = np.nan
    return df

def add_m3(df, thr):
    # Combined detector: alarm if the twin OR the voltage-limit check exceeds its own
    # validation threshold; score = the larger of the two threshold-normalised scores.
    df = df.copy()
    tt = df.dataset.map(lambda ds: thr[(ds, "twin")])
    tl = df.dataset.map(lambda ds: thr[(ds, "limits")])
    df["m3"] = np.maximum(df.twin / tt.clip(lower=1e-9), df.limits / tl.clip(lower=1e-9))
    return df

def auc_table(df):
    out = []
    for ds, g in df.groupby("dataset"):
        cl = g[g.attack == "clean"]
        for (a, m), gg in g[g.attack != "clean"].groupby(["attack", "magnitude"]):
            out.append({"dataset": ds, "attack": a, "magnitude": m, **{d: roc_auc(cl[d], gg[d]) for d in BASE}})
    return pd.DataFrame(out)

variants = {"charge from cycle start": dict(hysteresis=False),
            "charge from full charge": dict(hysteresis=False, anchor_full=True)}
val_runs, val_auc = {}, {}
for name, kw in variants.items():
    t0 = time.time()
    val_runs[name] = run(cells("val", TIER_V), twin_kw=kw)
    val_auc[name] = auc_table(val_runs[name])
    print(f"{name:11s}: mean validation twin AUC {val_auc[name].twin.mean():.3f} ({time.time() - t0:.0f} s)")
best_variant = max(val_auc, key=lambda k: val_auc[k].twin.mean())
TWIN_KW = variants[best_variant]
val = val_runs[best_variant]
# each base detector alone: 1 % false alarms on clean validation cycles; the combined
# detector uses 0.5 % per component so that together they stay near 1 %
thresholds = {(ds, d): threshold_at_fpr(val[(val.dataset == ds) & (val.attack == "clean")][d], 0.01)
              for ds in val.dataset.unique() for d in BASE}
comp_thr = {(ds, d): threshold_at_fpr(val[(val.dataset == ds) & (val.attack == "clean")][d], 0.005)
            for ds in val.dataset.unique() for d in ("twin", "limits")}
val = add_m3(val, comp_thr)
for ds in val.dataset.unique():
    thresholds[(ds, "m3")] = 1.0
import json
_prev = json.loads((OUT_DIR / "twin_config.json").read_text()) if (OUT_DIR / "twin_config.json").is_file() else {}
_r0 = _prev.get("r0_constraint")   # R0 settings adopted later (Notebook 41) are kept
(OUT_DIR / "twin_config.json").write_text(json.dumps({"variant": best_variant,
    "twin_kw": {**TWIN_KW, **({k: _r0[k] for k in ("r0_min", "r0_weight")} if _r0 else {})},
    **({"r0_constraint": _r0} if _r0 else {})}))
print("Selected twin variant:", best_variant)
print(pd.Series({f"{ds}/{d}": round(v, 3) for (ds, d), v in thresholds.items()}).to_string())"""),
md("## 2. Held-out test cells (scored once)"),
code("""t0 = time.time()
test = add_m3(run(cells("test", TIER_V), twin_kw=TWIN_KW), comp_thr)
test.to_parquet(OUT_DIR / "m3_v2_test_scores.parquet", index=False)
print(f"✓ {test.cell.nunique()} test cells, {len(test):,} scored cycles ({time.time() - t0:.0f} s)")

def detection_table(df):
    rows = []
    for ds, g in df.groupby("dataset"):
        cl = g[g.attack == "clean"]
        rows.append({"dataset": ds, "attack": "clean (false alarms)", "magnitude": 0,
                     **{f"{d}_rate": float((cl[d] > thresholds[(ds, d)]).mean()) for d in DETECTORS},
                     **{f"{d}_auc": np.nan for d in DETECTORS}})
        for (a, m), gg in g[g.attack != "clean"].groupby(["attack", "magnitude"]):
            rows.append({"dataset": ds, "attack": a, "magnitude": m,
                         **{f"{d}_rate": float((gg[d] > thresholds[(ds, d)]).mean()) for d in DETECTORS},
                         **{f"{d}_auc": roc_auc(cl[d], gg[d]) for d in DETECTORS}})
    return pd.DataFrame(rows)

det = detection_table(test)
det.to_csv(OUT_DIR / "m3_v2_test_detection.csv", index=False)
pooled = []
for (a, m), g in det[det.attack != "clean (false alarms)"].groupby(["attack", "magnitude"]):
    pooled.append({"attack": a, "magnitude": m, **{c: g[c].mean() for c in det.columns if c.endswith(("_rate", "_auc"))}})
pooled = pd.DataFrame(pooled)
print("False alarms on clean test cycles (target 1 %):")
print(det[det.attack == "clean (false alarms)"][["dataset"] + [f"{d}_rate" for d in DETECTORS]].round(3).to_string(index=False))
print("\\nDetection rate at the 1 %-false-alarm threshold and AUC (mean over datasets):")
print(pooled.round(3).to_string(index=False))"""),
md("""## 2b. Multi-cycle detection

A persistent attack corrupts the same sensor in every cycle. Per-cycle twin scores are standardized against clean validation cycles (median/MAD per dataset) and accumulated with a one-sided CUSUM over runs of N successive evaluation cycles of the same cell. The threshold gives 1 % false alarms over N-cycle runs of clean validation data. Evaluation cycles are spread over each cell's life, so a run represents repeated observations of the same persistently attacked sensor."""),
code("""from battery_loader.detect import multicycle_scores
val.to_parquet(OUT_DIR / "m3_v2_val_scores.parquet", index=False)
ref = val[val.attack == "clean"]
mc_rows = []
for N in (1, 3, 5):
    mv, mt = multicycle_scores(val, ref, n_cycles=N), multicycle_scores(test, ref, n_cycles=N)
    thr_n = {ds: threshold_at_fpr(g[g.attack == "clean"].score, 0.01) for ds, g in mv.groupby("dataset")}
    for ds, g in mt.groupby("dataset"):
        for (a, m), gg in g.groupby(["attack", "magnitude"]):
            mc_rows.append({"dataset": ds, "attack": a, "magnitude": m, "N": N, "rate": float((gg.score > thr_n[ds]).mean())})
mc = pd.DataFrame(mc_rows)
mc.to_csv(OUT_DIR / "m3_v2_multicycle.csv", index=False)
mc_table = mc.pivot_table(index=["attack", "magnitude"], columns=["dataset", "N"], values="rate").round(3)
print("Share of N-cycle runs flagged on test cells (clean = false alarms; threshold 1 % on clean validation runs):")
print(mc_table.to_string())"""),
md("## 3. Tier C genuine ageing: false alarms on honest degradation"),
code("""ctrl_cells = cells("control")
if ctrl_cells:
    ctrl = run(ctrl_cells, twin_kw=TWIN_KW, attacks={})
    ctrl["m3"] = np.maximum(ctrl.twin / max(v for (ds, d), v in comp_thr.items() if d == "twin"),
                            ctrl.limits / max(max(v for (ds, d), v in comp_thr.items() if d == "limits"), 1e-9))
    chem_thr = {}
    for d in BASE:   # Tier C datasets have no validation cells: use the strictest Tier V threshold
        chem_thr[d] = max(v for (ds, dd), v in thresholds.items() if dd == d)
    chem_thr["m3"] = 1.0
    ctrl_fpr = ctrl.groupby("dataset").apply(lambda g: pd.Series({d: float((g[d] > chem_thr[d]).mean()) for d in DETECTORS}))
    print(ctrl_fpr.round(3).to_string())
else:
    ctrl_fpr = pd.DataFrame()
    print("No timed Tier C cells in this bundle.")"""),
md("## 4. Figures"),
code("""fams = list(ATTACKS)
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, fam in zip(axes.ravel(), fams):
    g = pooled[pooled.attack == fam]
    for d, style in zip(DETECTORS, ["o-", "v-.", "s--", "^:", "D-"]):
        ax.plot(g.magnitude, g[f"{d}_auc"], style, label=d)
    ax.set_title(fam.replace("_", " ")); ax.set_ylim(0.3, 1.02); ax.axhline(0.5, color="gray", lw=0.8)
    ax.set_xlabel("attack magnitude"); ax.set_ylabel("AUC (test)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    if fam.endswith(("_mV", "_pct")) and len(g) > 1:
        ax.set_xscale("log")
plt.suptitle("Detection AUC on held-out test cells: per-cell twin vs baselines", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "m3_v2_auc_vs_magnitude.png", dpi=150)
plt.close()

# Example residual trace: one test cell, clean vs +15 mV bias
cell = cells("test", TIER_V)[0]
cyc = cell_cycles(b.streams, cell); ks = sorted(cyc)
tw = fit_twin([cyc[ks[0]][:3], cyc[ks[1]][:3]], **TWIN_KW)
t, v, i, _ = cyc[ks[2]]
on = int(0.3 * len(t))
r_clean = tw.residual_mV(t, v, i, align_rows=slice(0, on))
vb = v.copy(); vb[on:] += 0.015
r_bias = tw.residual_mV(t, vb, i, align_rows=slice(0, on))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
ax[0].plot((t - t[0]) / 60, v, lw=1); ax[0].set_title(f"{cell}: measured voltage"); ax[0].set_xlabel("min"); ax[0].set_ylabel("V")
ax[1].plot((t - t[0]) / 60, r_clean, lw=1, label="clean"); ax[1].plot((t - t[0]) / 60, r_bias, lw=1, label="+15 mV bias from 30 %")
ax[1].axvline((t[on] - t[0]) / 60, color="k", ls="--", lw=0.8); ax[1].set_title("Twin residual (measured - predicted)")
ax[1].set_xlabel("min"); ax[1].set_ylabel("mV"); ax[1].legend(); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "m3_v2_residual_example.png", dpi=150); plt.close()
print("✓ Figures saved to", OUT_DIR)"""),
code("""report = ["# M1 v2 / M3 v2: per-cell physics twin and attack detection (real data)", "",
          f"Bundle v{b.manifest['version']}; twin variant chosen on validation: {best_variant}; thresholds: 1 % false alarms on clean validation cycles.", "",
          "## False alarms on clean test cycles", "```", det[det.attack == "clean (false alarms)"].round(3).to_string(index=False), "```", "",
          "## Detection on test cells (mean over datasets)", "```", pooled.round(3).to_string(index=False), "```", "",
          "## Multi-cycle detection (share of N-cycle test runs flagged)", "```", mc_table.to_string(), "```", "",
          "## Tier C genuine ageing false-alarm rate", "```", ctrl_fpr.round(3).to_string() if len(ctrl_fpr) else "n/a", "```"]
(OUT_DIR / "m3_v2_report.md").write_text("\\n".join(report))
print("✓ Report:", OUT_DIR / "m3_v2_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "14_m3_twin_detection.ipynb")
print("wrote notebooks/14_m3_twin_detection.ipynb")
