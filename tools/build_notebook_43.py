"""Generate notebooks/43_ekf_noise_sweep.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# The EKF Cannot Be Good at Both: a Sweep of Its Noise Settings

Faculty review of Draft 11: "default EKF fails" can be dismissed as a straw man, because a tuned EKF narrows the gap and the claim then rests on the authors' own noise settings. This notebook sweeps the EKF's process noise Q and measurement noise R over a wide grid and reports, for every setting:

* **SoC estimation error on clean cycles.** The filter is started with an initial state-of-charge error of −10 %, 0 and +10 % of the charge range (a BMS rarely knows the starting SoC exactly) and its charge-offset estimate is compared with the true offset of the cycle (the constant offset that best aligns the twin with the clean measured voltage over the whole cycle). RMSE over the cycle, in % of the charge range, averaged over the three starts.
* **SoC error under honest current-sensor error.** The same clean cycles with the current read through a sensor with a 1 % gain error or a 0.5 % offset (both signs, no attack); the filter must follow the charge error this causes, which is exactly what a current attack also produces. RMSE against the true offset trajectory, mean over the four cases.
* **Detection AUC under attack** with the onset-free chi-square score (largest window of normalised innovations over the cycle, relative to the history median), on the same cases as the twin.
* **The filter gain K** (median |K| over the second half of the clean cycle), to link the sweep to Proposition 1: under a constant current gain error the innovation mean settles at a/K, so a filter with the gain needed to correct a wrong initial SoC also absorbs the attack.

The open-loop twin and the SoC check are scored on the same cases; they do not depend on the EKF setting, so they are horizontal lines in the trade-off plot: an architecture that estimates SoC with a well-tuned EKF and detects with an open-loop reference gets both.

Protocol: consecutive-cycle bundle, onset-free history reference, twin as reported (`outputs/m3_v2/twin_config.json`). Validation cells mark the two settings a designer would pick (lowest SoC error; highest detection AUC); test cells are reported."""),
code("""import sys, os, time, json, warnings, zlib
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
from battery_loader.detect import (ARX, ONSET_MODES, blind_cases, chi2_blocks, ekf_batch, history_reference,
                                   roc_auc, twin_score_blind, _blocks_score)
from battery_loader.baselines import ChargeLookup, soc_reference
from battery_loader.twin import _current_terms
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_ekf_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
Q_GRID = 10.0 ** np.arange(-6, 0)            # process noise, fraction of the charge range per sample
R_GRID = 10.0 ** np.arange(-2, 4)            # measurement noise, multiple of the twin's fit variance
QQ, RR = [a.ravel() for a in np.meshgrid(Q_GRID, R_GRID, indexing="ij")]
SETTINGS = [f"q{np.log10(q):+.0f}_r{np.log10(r):+.0f}" for q, r in zip(QQ, RR)]
DEFAULT = "q-3_r+0"; TUNED_D11 = "q-4_r+1"   # Draft 11: default, and tuned (Q 10x lower, R 10x higher)
X0_FRACS = (-0.1, 0.0, 0.1)
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
CURRENT = ("current_gain_pct", "current_offset_pct", "coordinated_pct")
VOLTAGE = ("voltage_bias_mV", "voltage_drift_mV")
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, ds):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and c.startswith(ds + "/") and not c.startswith("XJTU/RW_")]
print(len(SETTINGS), "EKF settings;", {s: {ds: len(cells(s, ds)) for ds in ("HUST", "XJTU")} for s in ("val", "test")}, f"{N_JOBS} workers")"""),
code("""def true_offset(tw, t, v, i, n_grid=801):
    # constant charge offset that best aligns the twin with the clean measured voltage over the cycle
    span = tw.knots[-1] - tw.knots[0]
    offs = np.linspace(-0.4 * span, 0.4 * span, n_grid)
    ic = -tw.dis_sign * np.asarray(i, float)
    q, _, lp = _current_terms(t, ic, tw.taus, False, False, tw.anchor_full)
    n = len(tw.knots)
    rest = tw.coef[n] * ic + sum(tw.coef[n + 1 + j] * lp[j][:, 0] for j in range(len(lp)))
    err = [np.mean((v - np.interp(q + o, tw.knots, tw.coef[:n]) - rest) ** 2) for o in offs]
    return float(offs[int(np.argmin(err))])

def sensor_errors(i):
    # BMS current-sensor accuracy of about 1 % (gain) and 0.5 % of the mean current (offset), both signs
    off = 0.005 * float(np.mean(np.abs(i)))
    return [("gain+1%", i * 1.01), ("gain-1%", i * 0.99), ("offset+0.5%", i + off), ("offset-0.5%", i - off)]

def _cell(stream, cell):
    rows, soc_rows = [], []
    for r_id, part in stream.groupby("run"):
        for base, hist, tw, (t, v, i), cases in blind_cases(part, cell, ATT, ONSET_MODES, 2, TWIN_KW):
            try:
                ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
                look = ChargeLookup(hist, tw.dis_sign); smed, smad = soc_reference(hist, tw.dis_sign)
            except np.linalg.LinAlgError:
                continue
            hb = [ekf_batch(tw, *h, QQ, RR) for h in hist]
            ekf_ref = np.median(np.concatenate([chi2_blocks(o["nu"], o["S"], 20) for o in hb], axis=1), axis=1)
            ekf_ref = np.maximum(ekf_ref, 1e-12)
            span = float(tw.knots[-1] - tw.knots[0]); c = true_offset(tw, t, v, i)
            soc = {"cell": cell, "dataset": base["dataset"], "run": int(r_id), "cycle": base["cycle"]}
            for x0f in X0_FRACS:
                o = ekf_batch(tw, t, v, i, QQ, RR, x0=x0f * span)
                soc[f"rmse_{x0f:+.1f}"] = 100.0 * np.sqrt(np.mean((o["x"] - c) ** 2, axis=1)) / span
                if x0f == 0.0:
                    soc["gain"] = np.median(np.abs(o["K"][:, len(t) // 2:]), axis=1)
            # honest current-sensor errors (no attack): the EKF must follow the charge error they cause
            q_true = _current_terms(t, -tw.dis_sign * i, tw.taus, False, False, tw.anchor_full)[0]
            for name, i_meas in sensor_errors(i):
                q_meas = _current_terms(t, -tw.dis_sign * i_meas, tw.taus, False, False, tw.anchor_full)[0]
                x_true = c + q_true - q_meas
                o = ekf_batch(tw, t, v, i_meas, QQ, RR)
                soc[f"sens_{name}"] = 100.0 * np.sqrt(np.mean((o["x"] - x_true) ** 2, axis=1)) / span
            soc_rows.append(soc)
            for mode, fam, mag, frac, vv, ii in cases:
                o = ekf_batch(tw, t, vv, ii, QQ, RR)
                bl = chi2_blocks(o["nu"], o["S"], 20)
                rows.append({**base, "run": int(r_id), "mode": mode, "attack": fam, "magnitude": mag,
                             "twin": twin_score_blind(tw, ref, t, vv, ii, "none"),
                             "soc_check": _blocks_score((look.disagreement(t, vv, ii) - smed) / smad),
                             "ekf": (bl.max(axis=1) if bl.shape[1] else np.zeros(len(QQ))) / ekf_ref})
    return rows, soc_rows

def run(cell_list):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_cell)(groups[c], c) for c in cell_list)
    rows = [r for p in parts for r in p[0]]; soc = [r for p in parts for r in p[1]]
    ekf = np.vstack([r.pop("ekf") for r in rows])
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(ekf, columns=[f"ekf_{s}" for s in SETTINGS])], axis=1)
    srows = []
    for r in soc:
        for j, s in enumerate(SETTINGS):
            srows.append({k: r[k] for k in ("cell", "dataset", "run", "cycle")} | {"setting": s, "q": QQ[j], "r": RR[j],
                         "gain": r["gain"][j], **{k: r[k][j] for k in r if k.startswith(("rmse_", "sens_"))}})
    return df, pd.DataFrame(srows)"""),
md("## 1. Score validation and test cells"),
code("""t0 = time.time()
res = {}
for split in ("val", "test"):
    res[split] = run(cells(split, "HUST") + cells(split, "XJTU"))
    res[split][0].to_parquet(OUT_DIR / f"ekf_sweep_{split}_scores.parquet", index=False)
    res[split][1].to_parquet(OUT_DIR / f"ekf_sweep_{split}_soc.parquet", index=False)
    print(split, len(res[split][0]), "cases", f"({time.time() - t0:.0f} s)")"""),
md("## 2. Trade-off per setting"),
code("""def summary(df, soc):
    out = []
    for ds in ("HUST", "XJTU"):
        g = df[df.dataset == ds]; cl = g[g["mode"] == "clean"]; att = g[g["mode"] != "clean"]
        grp = list(att.groupby(["mode", "attack", "magnitude"]))
        def mean_auc(col, fams=None):
            return float(np.mean([roc_auc(cl[col], gg[col]) for (m, a, mg), gg in grp if fams is None or a in fams]))
        s = soc[soc.dataset == ds].copy(); s["rmse"] = s[[c for c in s if c.startswith("rmse_")]].mean(axis=1)
        s["rmse_sensor"] = s[[c for c in s if c.startswith("sens_")]].mean(axis=1)
        sm = s.groupby("setting").agg(soc_rmse=("rmse", "mean"), soc_rmse_start_err=("rmse_+0.1", "mean"),
                                      soc_rmse_no_err=("rmse_+0.0", "mean"), soc_rmse_sensor=("rmse_sensor", "mean"),
                                      gain=("gain", "median"))
        for j, st in enumerate(SETTINGS):
            out.append({"dataset": ds, "setting": st, "q": QQ[j], "r": RR[j], **sm.loc[st].to_dict(),
                        "auc_all": mean_auc(f"ekf_{st}"), "auc_current": mean_auc(f"ekf_{st}", CURRENT),
                        "auc_voltage": mean_auc(f"ekf_{st}", VOLTAGE)})
        for det in ("twin", "soc_check"):
            out.append({"dataset": ds, "setting": det, "auc_all": mean_auc(det), "auc_current": mean_auc(det, CURRENT),
                        "auc_voltage": mean_auc(det, VOLTAGE)})
    out = pd.DataFrame(out); out["auc_worse_family"] = out[["auc_current", "auc_voltage"]].min(axis=1)
    return out
tab = {s: summary(*res[s]) for s in ("val", "test")}
for s, t in tab.items():
    t.to_csv(OUT_DIR / f"ekf_sweep_{s}_summary.csv", index=False)
# the two settings a designer would pick on validation cells (HUST and XJTU together)
v = tab["val"][tab["val"].setting.isin(SETTINGS)].groupby("setting")[["soc_rmse", "auc_all"]].mean()
v2 = tab["val"][tab["val"].setting.isin(SETTINGS)].groupby("setting")[["soc_rmse_sensor"]].mean()
PICK = {"best SoC (val)": v.soc_rmse.idxmin(), "best SoC under sensor error (val)": v2.soc_rmse_sensor.idxmin(),
        "best detection (val)": v.auc_all.idxmax(),
        "default (Draft 11)": DEFAULT, "tuned (Draft 11)": TUNED_D11}
print("picked on validation:", PICK)
tt = tab["test"]
show = tt[tt.setting.isin(list(PICK.values()) + ["twin", "soc_check"])].copy()
show["label"] = show.setting.map({v_: k for k, v_ in PICK.items()}).fillna(show.setting)
print(show[["dataset", "label", "setting", "soc_rmse", "soc_rmse_sensor", "gain", "auc_all", "auc_current", "auc_voltage", "auc_worse_family"]].round(3).to_string(index=False))
ek = tt[tt.setting.isin(SETTINGS)]
for ds, g in ek.groupby("dataset"):
    best = g.loc[g.auc_worse_family.idxmax()]
    print(ds, "Spearman(SoC RMSE, AUC all):", round(g.soc_rmse.corr(g.auc_all, method="spearman"), 3),
          " Spearman(gain, AUC current):", round(g.gain.corr(g.auc_current, method="spearman"), 3),
          " Spearman(gain, AUC voltage):", round(g.gain.corr(g.auc_voltage, method="spearman"), 3))
    print(f"  best EKF on its worse attack family: {best.setting} (current {best.auc_current:.3f}, voltage {best.auc_voltage:.3f});",
          "twin:", tt[(tt.dataset == ds) & (tt.setting == "twin")][["auc_current", "auc_voltage"]].round(3).to_dict("records")[0])"""),
code("""fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
for ax, ds in zip(axes[:2], ("HUST", "XJTU")):
    g = tt[(tt.dataset == ds) & tt.setting.isin(SETTINGS)]
    sc_ = ax.scatter(g.soc_rmse, g.auc_all, c=np.log10(g.gain.clip(lower=1e-6)), cmap="viridis", s=36)
    for lbl, st in PICK.items():
        p = g[g.setting == st]
        ax.annotate(lbl, (p.soc_rmse.iloc[0], p.auc_all.iloc[0]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    for det, col in (("twin", "C3"), ("soc_check", "C1")):
        ax.axhline(tt[(tt.dataset == ds) & (tt.setting == det)].auc_all.iloc[0], color=col, ls="--", lw=1,
                   label=f"{'open-loop twin' if det == 'twin' else 'SoC check'} (any EKF setting)")
    ax.set_xscale("log"); ax.set_xlabel("EKF SoC error on clean cycles, RMSE (% of charge range)")
    ax.set_ylabel("mean detection AUC (onset-free)"); ax.set_title(ds); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower right")
plt.colorbar(sc_, ax=axes[1], label="log10 median filter gain |K|")
g = tt[(tt.dataset == "HUST") & tt.setting.isin(SETTINGS)]
axes[2].scatter(g.auc_voltage, g.auc_current, c=np.log10(g.gain.clip(lower=1e-6)), cmap="viridis", s=36, label="EKF settings")
tw_ = tt[(tt.dataset == "HUST") & (tt.setting == "twin")].iloc[0]
axes[2].scatter([tw_.auc_voltage], [tw_.auc_current], marker="*", s=200, color="C3", label="open-loop twin")
axes[2].plot([0.4, 1.0], [0.4, 1.0], color="0.7", lw=0.8)
axes[2].set_xlabel("mean AUC, voltage bias and drift"); axes[2].set_ylabel("mean AUC, current gain, offset, coordinated")
axes[2].set_title("HUST: the gain decides which attacks the EKF sees"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "ekf_tradeoff.png", dpi=150); plt.close(); display(Image(OUT_DIR / "ekf_tradeoff.png"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, ds in zip(axes, ("HUST", "XJTU")):
    g = tt[(tt.dataset == ds) & tt.setting.isin(SETTINGS)]
    ax.scatter(g.soc_rmse_sensor, g.auc_current, s=28, color="C0", label="EKF: current attacks")
    ax.scatter(g.soc_rmse_sensor, g.auc_voltage, s=28, color="C2", marker="s", label="EKF: voltage bias and drift")
    tw_ = tt[(tt.dataset == ds) & (tt.setting == "twin")].iloc[0]
    ax.axhline(tw_.auc_current, color="C0", ls="--", lw=1, label="open-loop twin: current")
    ax.axhline(tw_.auc_voltage, color="C2", ls=":", lw=1, label="open-loop twin: voltage")
    ax.set_xscale("log"); ax.set_xlabel("EKF SoC error under honest 1 % current-sensor error, RMSE (% of charge range)")
    ax.set_ylabel("mean detection AUC (onset-free)"); ax.set_title(ds); ax.grid(alpha=0.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "ekf_tradeoff_sensor.png", dpi=150); plt.close(); display(Image(OUT_DIR / "ekf_tradeoff_sensor.png"))
for ds, g in ek.groupby("dataset"):
    print(ds, "Spearman(SoC RMSE under sensor error, AUC current):", round(g.soc_rmse_sensor.corr(g.auc_current, method="spearman"), 3),
          " (, AUC voltage):", round(g.soc_rmse_sensor.corr(g.auc_voltage, method="spearman"), 3))
(OUT_DIR / "ekf_sweep_config.json").write_text(json.dumps({"q_grid": Q_GRID.tolist(), "r_grid": R_GRID.tolist(),
    "x0_fracs": X0_FRACS, "picked_on_validation": PICK, "twin_kw": TWIN_KW, "attacks": ATT}, indent=1))
(OUT_DIR / "ekf_sweep_report.md").write_text("\\n".join([
    "# EKF noise sweep: estimation against detection (Notebook 43)", "",
    "Consecutive-cycle bundle, onset-free scores, test cells. SoC RMSE in % of the charge range, mean over initial SoC errors of -10, 0 and +10 %.", "",
    "Settings picked on validation: " + json.dumps(PICK), "", "## Picked settings and the open-loop detectors (test)", "```",
    show[["dataset", "label", "setting", "soc_rmse", "soc_rmse_sensor", "gain", "auc_all", "auc_current", "auc_voltage", "auc_worse_family"]].round(3).to_string(index=False), "```", "",
    "## Every setting (test)", "```", ek[["dataset", "setting", "soc_rmse", "soc_rmse_sensor", "soc_rmse_no_err", "gain", "auc_all", "auc_current", "auc_voltage"]].round(3).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "ekf_sweep_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "43_ekf_noise_sweep.ipynb")
print("wrote notebooks/43_ekf_noise_sweep.ipynb")
