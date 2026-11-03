"""Generate notebooks/25_trust_aware_soh.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Trust-Aware SOH: How Far Attacks Move the Estimate, and What the Gate Withholds

The SOH model of Notebook 13 reads the charge and discharge Q(V) curves of a cycle. A manipulated voltage or current changes those curves, so it changes the SOH estimate. This notebook measures that change and the effect of the gate: an SOH estimate is released only if the cycle passes the onset-free twin check of Notebook 19 (threshold at 1 % false alarms on clean validation cycles).

**Setup.** For HUST and XJTU (the datasets with recorded clocks and stream cycles), the model Notebook 13 selected (gradient boosting) is retrained on the training cells with the same voltage window. Each evaluated stream cycle of a test cell is scored clean and under each attack applied over the whole cycle. The Q(V) curves are rebuilt from the cycle's samples, with charge moved integrated from the (possibly manipulated) current, as a BMS would count it; mean currents come from the same samples and mean temperature from the cycle table (no attack here touches temperature).

**Quantity.** The SOH shift is the estimate from the attacked cycle minus the estimate from the same cycle clean, both from rebuilt curves. A shift above 1 percentage point (about the model's test RMSE) is called harmful. The rebuilt clean estimate is also compared with the estimate from the bundle's stored curves, to show the rebuild itself."""),
code("""import sys, os, json, time, warnings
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
from battery_loader.bundle import load_bundle, V_GRID, DATASET_CHEMISTRY
from battery_loader.soh_curves import (label_cycles, choose_band, curve_features, features_from_curves,
                                       stream_curves, make_models, SCALAR_FEATURES)
from battery_loader.detect import blind_cases, history_reference, twin_score_blind, ARX
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m2_gate"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
ONSET = json.loads((OUTPUTS / "m3_onset" / "onset_config.json").read_text())
ALIGN, THR = ONSET["align"], ONSET["thresholds"]                  # chosen in Notebook 19
HARM = 1.0                                                        # percentage points
ATTACKS = {"voltage_bias_mV": (10, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
           "current_offset_pct": (2,), "coordinated_pct": (5, 10), "voltage_freeze": (1,)}
b = load_bundle(BUNDLE)
cyc = label_cycles(b)
STREAM_CELLS = set(b.streams.cell.unique())
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
DATASETS = ["HUST", "XJTU"]
test_cells = [c for c in b.manifest["splits"]["test"] if c.split("/")[0] in DATASETS and c in timed and c in STREAM_CELLS]
print(f"✓ align={ALIGN}; {len(test_cells)} timed HUST/XJTU test cells with stream cycles; {N_JOBS} workers")"""),
md("## 1. Retrain the selected SOH models (training cells, Notebook 13 windows)"),
code("""models = {}
for ds in DATASETS:
    tr = cyc[(cyc.dataset == ds) & (cyc.split == "train")]
    band = choose_band(b, tr.row.to_numpy())
    X = curve_features(b, tr, band)
    keep = np.isfinite(X).any(0) & (np.nanstd(X, axis=0) > 1e-12)
    models[ds] = (make_models()["Gradient boosting"].fit(X[:, keep], tr.soh), band, keep, V_GRID[DATASET_CHEMISTRY[ds]])
    print(f"{ds}: {len(tr):,} training cycles, window {band.chg.sum()} chg + {band.dis.sum()} dis points")"""),
md("## 2. SOH shift and twin score for every evaluated test cycle"),
code("""ctab = b.cycles.assign(row=np.arange(len(b.cycles))).set_index(["cell", "cycle"])

def _one(stream, cell):
    ds = cell.split("/")[0]
    model, band, keep, grid = models[ds]
    thr = THR[f"{ds}/twin"]
    out = []
    for base, hist, tw, (t, v, i), cases in blind_cases(stream, cell, attacks=ATTACKS, modes=("start",),
                                                        twin_kw=TWIN_KW):
        try:
            ref = history_reference(tw, ARX.fit(hist), hist, ALIGN, ekf=False)
        except np.linalg.LinAlgError:
            continue
        rec = ctab.loc[(cell, base["cycle"])]
        def soh(vv, ii):
            ch, di, ic, idis = stream_curves(t, vv, ii, tw.dis_sign, grid)
            X = features_from_curves(ch[None], di[None], np.array([[rec.temp_mean_C, ic, idis]]), band)
            return float(model.predict(X[:, keep])[0])
        Xb = features_from_curves(b.chg[[rec.row]], b.dis[[rec.row]], rec[SCALAR_FEATURES].to_numpy(float)[None], band)
        stored = float(model.predict(Xb[:, keep])[0])
        clean = None
        for mode, fam, mag, frac, vv, ii in cases:
            est = soh(vv, ii)
            clean = est if fam == "clean" else clean
            score = twin_score_blind(tw, ref, t, vv, ii, ALIGN)
            out.append({**base, "attack": fam, "magnitude": mag, "soh_est": est, "soh_shift": est - clean,
                        "soh_stored_curves": stored, "twin_score": score, "flagged": bool(score > thr)})
    return out

t0 = time.time()
groups = {c: g for c, g in b.streams[b.streams.cell.isin(test_cells)].groupby("cell")}
parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c) for c in test_cells)
res = pd.DataFrame([r for p in parts for r in p])
res.to_csv(OUT_DIR / "soh_gate_scores.csv", index=False)
print(f"✓ {res.cell.nunique()} cells, {res[res.attack == 'clean'].shape[0]} cycles, {len(res):,} scored cases "
      f"({time.time() - t0:.0f} s)")
cl = res[res.attack == "clean"]
rebuild = (cl.soh_est - cl.soh_stored_curves).groupby(cl.dataset).describe()[["count", "25%", "50%", "75%"]]
print("Rebuilt minus stored-curve SOH estimate on clean cycles (pp):")
print(rebuild.round(2).to_string())"""),
md("""## 3. Released estimates with and without the gate

Per attack: the median and 95th percentile of |SOH shift| over all cycles; the share of cycles with a harmful shift; the share flagged (estimate withheld); and the share of cycles whose estimate is both harmful and released by the gate. The clean rows give the share of clean estimates withheld."""),
code("""res["harmful"] = res.soh_shift.abs() > HARM
res["harm_released"] = res.harmful & ~res.flagged
def summarise(g):
    a = g.soh_shift.abs()
    released = a[~g.flagged]
    return pd.Series({"cycles": len(g), "median |shift| pp": a.median(), "p95 |shift| pp": a.quantile(0.95),
                      "harmful %": 100 * g.harmful.mean(), "flagged %": 100 * g.flagged.mean(),
                      "harmful and released %": 100 * g.harm_released.mean(),
                      "p95 |shift| released pp": released.quantile(0.95) if len(released) else np.nan})
summary = res.groupby(["dataset", "attack", "magnitude"]).apply(summarise).reset_index()
summary.to_csv(OUT_DIR / "soh_gate_summary.csv", index=False)
print(summary.round(2).to_string(index=False))"""),
md("## 4. Figure"),
code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = {"voltage_bias_mV": "C0", "voltage_drift_mV": "C9", "current_gain_pct": "C3", "current_offset_pct": "C1",
          "coordinated_pct": "C4", "voltage_freeze": "C2"}
for ax, ds in zip(axes, DATASETS):
    g = res[(res.dataset == ds) & (res.attack != "clean")]
    for fam, h in g.groupby("attack"):
        ax.scatter(np.maximum(h.twin_score, 1e-2), h.soh_shift.abs(), s=6, alpha=0.4, color=colors.get(fam, "k"), label=fam)
    c = res[(res.dataset == ds) & (res.attack == "clean")]
    ax.axvline(THR[f"{ds}/twin"], color="k", ls="--", lw=1, label="twin threshold (1 % false alarms)")
    ax.axhline(HARM, color="0.4", ls=":", lw=1, label=f"harmful shift ({HARM:g} pp)")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(0, 30)
    ax.set_xlabel("onset-free twin score"); ax.set_ylabel("|SOH shift| (percentage points)")
    ax.set_title(f"{ds}: {g.cell.nunique()} test cells; flagged estimates are withheld (right of the line)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, markerscale=2)
plt.tight_layout(); plt.savefig(OUT_DIR / "soh_gate.png", dpi=150); plt.close()
display(Image(OUT_DIR / "soh_gate.png"))
(OUT_DIR / "soh_gate_report.md").write_text("\\n".join([
    "# Trust-aware SOH (Notebook 25)", "",
    f"Gradient boosting SOH model (Notebook 13 windows) retrained on training cells; attacks over the whole cycle;",
    f"onset-free twin score (align `{ALIGN}`) with the Notebook 19 thresholds. Harmful: |SOH shift| > {HARM:g} pp.", "",
    "## Rebuilt minus stored-curve estimate on clean cycles (pp)", "```", rebuild.round(2).to_string(), "```", "",
    "## Per attack", "```", summary.round(2).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "soh_gate_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "25_trust_aware_soh.ipynb")
print("wrote notebooks/25_trust_aware_soh.ipynb")
