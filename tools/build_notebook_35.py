"""Generate notebooks/35_detection_delay.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Detection Delay: Sliding Windows Against False Alarms

The twin scores a cycle when it ends, so an attack that starts at 30 % of a cycle is flagged 39 min (HUST) to 75 min (XJTU) later. This notebook scores the same twin residual in **sliding windows** and in a running CUSUM and reports the delay against the false-alarm rate.

* Residual and reference: the onset-free twin of Notebook 19 (history reference from the two previous cycles, whole-cycle residual, charge offset not aligned), standardised as there.
* **Windowed score:** the block statistic of the twin score (robust shift of block medians combined with a CUSUM) on the trailing window of 5, 10 or 20 min, evaluated every half window.
* **Running CUSUM:** the two-sided CUSUM of 20-sample block medians along the cycle (the statistic inside the cycle score), alarm at the first block that exceeds the threshold.
* **Cycle end:** the existing detector, scored once at the end of the cycle.
* **False-alarm rate** is per clean cycle (an alarm anywhere in the cycle). For each detector and target rate (0.5, 1, 2, 5, 10, 20 %) the threshold is the corresponding quantile of the per-cycle maximum score on **validation** cells' clean cycles; test cells are scored once.
* **Delay** is the time from the attack onset (30 % of the cycle) to the end of the first window that ends after the onset and exceeds the threshold; cycles never flagged are counted as not detected."""),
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
from battery_loader.detect import ARX, _blocks_score, blind_cases, history_reference, _cusum_max
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_delay"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
STREAM_CELLS = set(b.streams.cell.unique())
def cells(split, ds):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and c in STREAM_CELLS and c.startswith(ds + "/")]
ATT = {"voltage_bias_mV": (25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (5, 10), "coordinated_pct": (5,), "voltage_freeze": (1,)}
WINDOWS_MIN = (5, 10, 20)
RATES = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)"""),
code("""def trace(t, z, w_s):
    \"\"\"Window ends (s) and window scores for trailing windows of w_s seconds, every half window.\"\"\"
    ends = np.arange(t[0] + w_s, t[-1] + 1e-6, w_s / 2.0); sc = []
    for e in ends:
        sel = (t > e - w_s) & (t <= e)
        sc.append(_blocks_score(z[sel]) if sel.sum() >= 20 else 0.0)
    return ends, np.array(sc)
def cusum_trace(t, z, k=0.5, block=20):
    nb = max(1, len(z) // block); idx = np.array_split(np.arange(len(z)), nb)
    zb = np.array([np.median(z[i]) for i in idx]); ends = np.array([t[i[-1]] for i in idx])
    pos = neg = 0.0; out = []
    for v in zb:
        pos = max(0.0, pos + v - k); neg = max(0.0, neg - v - k); out.append(max(pos, neg))
    return ends, np.array(out)
def _cell(stream, cell, attacks):
    rows = []
    for base, hist, tw, (t, v, i), cases in blind_cases(stream, cell, attacks, ("fixed30",), 2, TWIN_KW, 15):
        ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
        t0, onset_t = t[0], t[int(0.3 * len(t))]
        for mode, fam, mag, frac, vv, ii in cases:
            z = (tw.residual_mV(t, vv, ii) - ref.twin_med) / ref.twin_mad
            rec = {"cell": cell, "dataset": base["dataset"], "cycle": base["cycle"], "attack": fam, "magnitude": mag,
                   "onset_s": float(onset_t - t0), "end_s": float(t[-1] - t0)}
            for w in WINDOWS_MIN:
                e, s = trace(t, z, w * 60.0); rec[f"w{w}"] = (e - t0, s)
            e, s = cusum_trace(t, z); rec["cusum"] = (e - t0, s)
            rec["cycle_score"] = _blocks_score(z)
            rows.append(rec)
    return rows
def run(ds, split, attacks):
    cl = cells(split, ds); groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_cell)(groups[c], c, attacks) for c in cl)
    return [r for p in parts for r in p]
t0 = time.time()
val = {ds: run(ds, "val", {}) for ds in ("HUST", "XJTU")}
test = {ds: run(ds, "test", ATT) for ds in ("HUST", "XJTU")}
print({ds: f"val clean cycles {len(v)}, test cases {len(test[ds])}" for ds, v in val.items() for _ in [0]}, f"({time.time() - t0:.0f} s)")"""),
code("""DETS = [f"w{w}" for w in WINDOWS_MIN] + ["cusum"]
def thr_for(rows, det, rate):
    mx = np.array([r[det][1].max() for r in rows]); return float(np.quantile(mx, 1 - rate))
out = []
for ds in ("HUST", "XJTU"):
    clean_t = [r for r in test[ds] if r["attack"] == "clean"]
    for det in DETS + ["cycle_end"]:
        for rate in RATES:
            if det == "cycle_end":
                thr = float(np.quantile([r["cycle_score"] for r in val[ds]], 1 - rate))
            else:
                thr = thr_for(val[ds], det, rate)
            def alarm_time(r):
                if det == "cycle_end":
                    return r["end_s"] if r["cycle_score"] > thr else None
                e, s = r[det]; ok = (s > thr) & (e >= r["onset_s"]); return float(e[ok][0]) if ok.any() else None
            fa = np.mean([(r["cycle_score"] > thr) if det == "cycle_end" else bool((r[det][1] > thr).any()) for r in clean_t])
            for (a, m), grp in pd.DataFrame(test[ds])[lambda d: d.attack != "clean"].groupby(["attack", "magnitude"]):
                rs = [r for r in test[ds] if r["attack"] == a and r["magnitude"] == m]
                t_alarm = [alarm_time(r) for r in rs]; hit = np.array([x is not None for x in t_alarm])
                delay = np.array([(x - r["onset_s"]) / 60.0 for x, r in zip(t_alarm, rs) if x is not None])
                out.append({"dataset": ds, "detector": det, "target_fa": rate, "clean_fa_test": float(fa), "attack": a, "magnitude": m,
                            "n": len(rs), "detected": float(hit.mean()), "median_delay_min": float(np.median(delay)) if len(delay) else np.nan,
                            "p90_delay_min": float(np.quantile(delay, 0.9)) if len(delay) else np.nan})
res = pd.DataFrame(out); res.to_csv(OUT_DIR / "delay_detail.csv", index=False)
agg = res.groupby(["dataset", "detector", "target_fa"]).agg(clean_fa_test=("clean_fa_test", "first"), detected=("detected", "mean"),
                                                            median_delay_min=("median_delay_min", "median")).reset_index()
agg.to_csv(OUT_DIR / "delay_summary.csv", index=False)
key = res[(res.target_fa == 0.01)].pivot_table(index=["dataset", "attack", "magnitude"], columns="detector", values=["detected", "median_delay_min"]).round(2)
key.to_csv(OUT_DIR / "delay_key_1pct.csv")
print(agg[agg.dataset == "HUST"].round(3).to_string(index=False)); print(); print(key.to_string())"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
names = {"w5": "5 min window", "w10": "10 min window", "w20": "20 min window", "cusum": "running CUSUM", "cycle_end": "end of cycle"}
for det, c in zip(names, ("C0", "C1", "C2", "C3", "k")):
    g = agg[(agg.dataset == "HUST") & (agg.detector == det)].sort_values("target_fa")
    axes[0].plot(g.target_fa * 100, g.median_delay_min, c + "-o", ms=4, label=names[det]); axes[1].plot(g.target_fa * 100, g.detected, c + "-o", ms=4)
for ax in axes:
    ax.set_xscale("log"); ax.set_xlabel("target false-alarm rate per clean cycle (%)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("median delay after onset (min)"); axes[1].set_ylabel("share of attacked cycles detected (mean over attacks)"); axes[0].legend(fontsize=8)
axes[0].set_title("HUST test cells, attack at 30 % of the cycle")
plt.tight_layout(); plt.savefig(OUT_DIR / "delay.png", dpi=150); plt.close(); display(Image(OUT_DIR / "delay.png"))
(OUT_DIR / "delay_report.md").write_text("\\n".join([
    "# Detection delay with sliding windows (Notebook 35)", "",
    "Attack at 30 % of the cycle; thresholds at the stated per-cycle false-alarm rate on validation clean cycles; detected = alarm after the onset.", "",
    "## HUST: mean detection and median delay over the attacks", "```", agg[agg.dataset == "HUST"].round(3).to_string(index=False), "```", "",
    "## XJTU", "```", agg[agg.dataset == "XJTU"].round(3).to_string(index=False), "```", "",
    "## Per attack at 1 % target false alarms", "```", key.to_string(), "```"]))
print("✓ report:", OUT_DIR / "delay_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "35_detection_delay.ipynb")
print("wrote notebooks/35_detection_delay.ipynb")
