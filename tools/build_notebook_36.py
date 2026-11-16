"""Generate notebooks/36_temperature_resistance.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# A Temperature-Dependent Resistance for the Twin

The twin has no temperature input, yet resistance changes strongly with temperature in a vehicle. This notebook tests a temperature-dependent ohmic term on the datasets that record temperature and a clock (XJTU for detection; the Tier C cells SDU, SNL LFP, UL-Purdue and RWTH, where available, for false alarms).

* **Correction.** Resistance is modelled as R(T) = R0 (1 + beta (T - T_ref)), which adds the voltage term c I (T - T_ref) with c = R0 beta. T_ref is the mean temperature of the two history cycles, and c is estimated by least squares from the twin residual of the two history cycles on the regressor I (T - T_ref), so the twin itself and its fit are unchanged (a two-stage fit; the corrected residual is the residual minus c I (T - T_ref)). Reference median and MAD are recomputed on the corrected history residual.
* **Questions.** (1) Does the correction lower clean false alarms, in particular for cycles whose mean temperature differs from the history cycles? (2) Does it change detection AUC on XJTU (onset at the first sample)? (3) Is the fitted beta physically sensible (negative: resistance falls as the cell warms)?
* Alarm thresholds (1 % false alarms) are set per variant on XJTU validation cells' clean cycles; test cells and Tier C cells are scored once."""),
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
from battery_loader.detect import _blocks_score, apply_attack, roc_auc, threshold_at_fpr
from battery_loader.twin import cell_cycles, fit_twin
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m1_temperature"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & audit.has_temperature.astype(bool)])
def cells(split, ds):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and c in STREAM_CELLS and c.startswith(ds + "/")]
ATT = [("voltage_bias_mV", 25.0), ("voltage_bias_mV", 50.0), ("current_gain_pct", 5.0), ("current_gain_pct", 10.0), ("coordinated_pct", 5.0)]
print({"XJTU": {s: len(cells(s, "XJTU")) for s in ("val", "test")}, "control": {d: len(cells("control", d)) for d in ("SDU", "SNL_LFP", "UL_Purdue", "RWTH")}})"""),
code("""def _cell(stream, cell):
    cy = cell_cycles(stream, cell); ks = sorted(cy)
    dur = np.array([cy[k][0][-1] - cy[k][0][0] for k in ks]); typ = float(np.median(dur))
    reg = [k for k, d in zip(ks, dur) if typ > 0 and 0.5 * typ <= d <= 1.5 * typ and len(cy[k][0]) >= 40 and np.isfinite(cy[k][3]).all()
           and np.isfinite(cy[k][1]).all() and np.isfinite(cy[k][2]).all()]
    rows = []
    for j in range(2, len(reg)):
        hk = reg[j - 2:j]; hist = [cy[k][:3] for k in hk]
        try:
            tw = fit_twin(hist, **TWIN_KW)
        except np.linalg.LinAlgError:
            continue
        rh = [tw.residual_mV(*h) for h in hist]
        tbar = float(np.mean(np.concatenate([cy[k][3] for k in hk])))
        xh = [h[2] * (cy[k][3] - tbar) for h, k in zip(hist, hk)]
        xs, rs = np.concatenate(xh), np.concatenate(rh)
        c = float(xs @ (rs - np.median(rs)) / (xs @ xs + 1e-9))
        n = len(tw.knots); r0 = abs(float(tw.coef[n])) * 1000.0               # mOhm
        def stats(r):
            med = float(np.median(r)); return med, max(1.4826 * float(np.median(np.abs(r - med))), 1e-3)
        m0, s0 = stats(rs); m1, s1 = stats(rs - c * xs)
        t, v, i, T = cy[reg[j]]
        xe = i * (T - tbar)
        base = {"cell": cell, "dataset": cell.split("/")[0], "cycle": reg[j], "dT": float(T.mean() - tbar), "beta_per_C": c / max(r0, 1e-6),
                "r0_mohm": r0, "t_range_C": float(np.ptp(T))}
        cases = [("clean", 0.0, v, i)]
        r0_att = r0 / 1000.0
        for fam, mag in ATT:
            va, ia = apply_attack(v, i, fam, mag, 0, r0_att)
            cases.append((fam, mag, va, ia))
        for fam, mag, vv, ii in cases:
            r = tw.residual_mV(t, vv, ii); xe_ = ii * (T - tbar)
            rows.append({**base, "attack": fam, "magnitude": mag, "plain": _blocks_score((r - m0) / s0), "temp": _blocks_score((r - c * xe_ - m1) / s1)})
    return rows
def run(cl):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    return pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(_cell)(groups[c], c) for c in cl) for r in p])
t0 = time.time()
val = run(cells("val", "XJTU")); test = run(cells("test", "XJTU"))
ctrl = run([c for d in ("SDU", "SNL_LFP", "UL_Purdue", "RWTH") for c in cells("control", d)])
print(f"validation {len(val[val.attack == 'clean'])} clean cycles, test {len(test[test.attack == 'clean'])}, Tier C {len(ctrl[ctrl.attack == 'clean'])} ({time.time() - t0:.0f} s)")
THR = {v: threshold_at_fpr(val[val.attack == "clean"][v], 0.01) for v in ("plain", "temp")}
print({k: round(x, 1) for k, x in THR.items()})"""),
code("""rows = []
for name, df in (("XJTU test", test), ("Tier C", ctrl)):
    cl = df[df.attack == "clean"]
    for v in ("plain", "temp"):
        rows.append({"set": name, "variant": v, "clean_cycles": len(cl), "false_alarm": float((cl[v] > THR[v]).mean())})
    for bname, mask in (("|dT| < 1 C", cl.dT.abs() < 1), ("1 to 3 C", cl.dT.abs().between(1, 3)), (">= 3 C", cl.dT.abs() >= 3)):
        for v in ("plain", "temp"):
            rows.append({"set": name + ", " + bname, "variant": v, "clean_cycles": int(mask.sum()), "false_alarm": float((cl[v][mask] > THR[v]).mean()) if mask.any() else np.nan})
fa = pd.DataFrame(rows); fa.to_csv(OUT_DIR / "temperature_false_alarms.csv", index=False)
print(fa.pivot_table(index="set", columns="variant", values=["clean_cycles", "false_alarm"]).round(3).to_string())
auc = []
cl = test[test.attack == "clean"]
for (a, m), g in test[test.attack != "clean"].groupby(["attack", "magnitude"]):
    auc.append({"attack": a, "magnitude": m, **{f"auc_{v}": roc_auc(cl[v], g[v]) for v in ("plain", "temp")}})
auc = pd.DataFrame(auc); auc.to_csv(OUT_DIR / "temperature_auc_xjtu.csv", index=False); print(); print(auc.round(3).to_string(index=False))
allc = pd.concat([test.assign(set="XJTU"), ctrl.assign(set="Tier C")]); allc = allc[allc.attack == "clean"]
beta = allc.groupby("dataset").agg(cycles=("cycle", "size"), beta_median=("beta_per_C", "median"), beta_p10=("beta_per_C", lambda s: s.quantile(0.1)),
                                   beta_p90=("beta_per_C", lambda s: s.quantile(0.9)), dT_abs_median=("dT", lambda s: s.abs().median()),
                                   dT_abs_p95=("dT", lambda s: s.abs().quantile(0.95)), t_range_median=("t_range_C", "median"))
beta.to_csv(OUT_DIR / "temperature_beta.csv"); print(); print(beta.round(4).to_string())"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(allc.beta_per_C.clip(-0.2, 0.2), bins=60); axes[0].set_xlabel("fitted beta (relative resistance change per C)"); axes[0].set_ylabel("clean cycles")
axes[1].scatter(allc.dT.abs(), np.log10(allc.plain.clip(lower=0.1)), s=5, alpha=0.4, label="plain"); axes[1].scatter(allc.dT.abs(), np.log10(allc.temp.clip(lower=0.1)), s=5, alpha=0.4, label="temperature-corrected")
axes[1].set_xlabel("|mean temperature difference to the history cycles| (C)"); axes[1].set_ylabel("log10 twin score (clean)"); axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "temperature.png", dpi=150); plt.close(); display(Image(OUT_DIR / "temperature.png"))
(OUT_DIR / "temperature_report.md").write_text("\\n".join([
    "# Temperature-dependent resistance (Notebook 36)", "",
    f"Thresholds from XJTU validation clean cycles: {json.dumps({k: round(x, 1) for k, x in THR.items()})}.", "",
    "## Clean false alarms", "```", fa.pivot_table(index="set", columns="variant", values=["clean_cycles", "false_alarm"]).round(3).to_string(), "```", "",
    "## XJTU detection AUC (attack from the first sample)", "```", auc.round(3).to_string(index=False), "```", "",
    "## Fitted beta and temperature differences", "```", beta.round(4).to_string(), "```"]))
print("✓ report:", OUT_DIR / "temperature_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "36_temperature_resistance.ipynb")
print("wrote notebooks/36_temperature_resistance.ipynb")
