"""Generate notebooks/40_stealth_cusum_and_drive_cell.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# A Stealth Drift Tuned to the CUSUM Threshold, and the CALCE Drive-Cycle Cell

**Part 1: drift designed to stay under the multi-cycle CUSUM.** Notebook 28 swept the per-cycle rate of a stealth drift. The faculty asked for a drift *designed* to stay under the CUSUM threshold. Here the attacker is given the detector and a set of clean-and-attacked validation runs: the multi-cycle detector is the five-cycle CUSUM (slack 0.5) of the onset-free twin scores (standardised by the median and MAD of clean validation scores of the strategy) of Notebook 26, with its threshold at 1 % false alarms on clean validation runs. For each refit strategy (naive: history as received; gated: history only from cycles that passed detection) the attacker picks, on **validation** runs, the **largest drift rate (mV per cycle) whose CUSUM statistic stays below the threshold in at least 95 % of the validation runs**. That rate is then applied to the **test** runs, and the notebook reports how often it is detected there and the bias it reaches after 5 and after 25 cycles.

**Part 2: one real drive-cycle cell.** `CALCE_DYNAMIC/Channel_1-008` (DST, FUDS and US06 drive profiles) is the only drive-cycle cell with a recorded clock in the bundle. Its runs of consecutive cycles are scored with the onset-free twin, ARX and range check against the cell's own clean cycles (AUC only, since a single cell cannot set a threshold). The result is one cell and is indicative at most."""),
code("""import sys, os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.detect import sequence_scores, threshold_at_fpr, evaluate_cell_blind, roc_auc
from battery_loader.twin import cell_cycles
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_stealth_tuned"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"])
cons = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True), "cell"])
def cells(split):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and c.startswith("HUST/")]
START, N_RUN = 4, 5
RATES = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)
def _one(stream, cell, rate, gate):
    out = []
    for r, part in stream.groupby("run"):
        cyc = cell_cycles(part, cell)
        fam, mag, ramp = ("voltage_bias_mV", rate, rate) if rate else (None, 0.0, 0.0)
        rows = sequence_scores(cyc, cell, fam, mag, start=START, twin_kw=TWIN_KW, align="none", gate_threshold=gate, ramp=ramp)
        out += [{**row, "run": int(r), "rate": rate, "unit": f"{cell}#{int(r)}"} for row in rows]
    return out
def run(split, rates, gate=None):
    cl = cells(split); groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c, r, gate) for c in cl for r in rates)
    return pd.DataFrame([r for p in parts for r in p])
def cusum5(df, col, stats):
    med, mad = stats; out = []
    for (unit, rate), g in df.groupby(["unit", "rate"]):
        g = g[(g.position >= START) & (g.position < START + N_RUN)].sort_values("position")
        if len(g) < N_RUN:
            continue
        acc = best = 0.0
        for v in (g[col].to_numpy(float) - med) / mad:
            acc = max(0.0, acc + v - 0.5); best = max(best, acc)
        out.append({"unit": unit, "rate": rate, "score": best})
    return pd.DataFrame(out)
t0 = time.time()
v0 = run("val", [0.0]); thr_single = threshold_at_fpr(v0["naive"], 0.01)
v_clean = run("val", [0.0], thr_single)
print(f"clean validation runs scored ({time.time() - t0:.0f} s); single-cycle threshold (naive) {thr_single:.1f}")"""),
code("""STR = ["naive", "gated"]
clean = {"naive": v0, "gated": v_clean}
stats = {}
for s in STR:
    x = clean[s][s].to_numpy(float); med = float(np.median(x)); stats[s] = (med, max(1.4826 * float(np.median(np.abs(x - med))), 1e-6))
thr5 = {s: threshold_at_fpr(cusum5(clean[s], s, stats[s]).score, 0.01) for s in STR}
print("5-cycle CUSUM thresholds:", {k: round(v, 2) for k, v in thr5.items()})
val_att = run("val", list(RATES), thr_single); test_att = run("test", [0.0] + list(RATES), thr_single)
test_att.to_parquet(OUT_DIR / "stealth_tuned_test_scores.parquet", index=False)
rows = []
for s in STR:
    cv = cusum5(val_att, s, stats[s]); ct = cusum5(test_att, s, stats[s])
    for rate in RATES:
        v = cv[cv.rate == rate].score; t = ct[ct.rate == rate].score
        rows.append({"strategy": s, "rate_mV_per_cycle": rate, "val_runs": len(v), "val_share_under_threshold": float((v <= thr5[s]).mean()),
                     "test_runs": len(t), "test_share_detected": float((t > thr5[s]).mean()), "bias_after_5_cycles_mV": 5 * rate, "bias_after_25_cycles_mV": 25 * rate})
    cl0 = ct[ct.rate == 0.0].score; rows.append({"strategy": s, "rate_mV_per_cycle": 0.0, "val_runs": 0, "val_share_under_threshold": np.nan, "test_runs": len(cl0),
                                                  "test_share_detected": float((cl0 > thr5[s]).mean()), "bias_after_5_cycles_mV": 0, "bias_after_25_cycles_mV": 0})
tab = pd.DataFrame(rows); tab.to_csv(OUT_DIR / "stealth_tuned_table.csv", index=False)
chosen = {}
for s in STR:
    ok = tab[(tab.strategy == s) & (tab.val_share_under_threshold >= 0.95)]
    r = float(ok.rate_mV_per_cycle.max()); chosen[s] = r
    row = tab[(tab.strategy == s) & (tab.rate_mV_per_cycle == r)].iloc[0]
    print(f"{s}: attacker's rate {r} mV per cycle (under the threshold in {row.val_share_under_threshold:.0%} of validation runs); detected in {row.test_share_detected:.0%} of "
          f"{int(row.test_runs)} test runs; bias {5 * r:g} mV after 5 cycles, {25 * r:g} mV after 25")
print(); print(tab.round(3).to_string(index=False))
(OUT_DIR / "stealth_tuned_config.json").write_text(json.dumps({"thr5": thr5, "single_threshold_naive": thr_single, "chosen_rate": chosen, "rates": list(RATES), "slack": 0.5, "n_run": N_RUN}))"""),
md("## Part 2: the CALCE drive-cycle cell"),
code("""cell = "CALCE_DYNAMIC/Channel_1-008"
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10), "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
KEY = [(a, m) for a, ms in ATT.items() for m in ms]
stream = b.streams[b.streams.cell == cell]
rows = []
for r, part in stream.groupby("run"):
    try:
        rows += [{**x, "run": int(r)} for x in evaluate_cell_blind(part, cell, attacks=ATT, modes=("fixed30", "start", "random", "earlier"), twin_kw=TWIN_KW, aligns=("none",), ekf=False)]
    except Exception as e:
        print("run", r, "skipped:", repr(e)[:80])
d = pd.DataFrame(rows)
if len(d):
    cl = d[d["mode"] == "clean"]
    print(f"{cl.cycle.nunique()} clean cycles scored over {d.run.nunique()} runs; median twin fit error {cl.fit_rmse_mV.median():.1f} mV; cycle lengths (s) in the first run: see Notebook 29")
    out = []
    for (mode, a, m), g in d[d["mode"] != "clean"].groupby(["mode", "attack", "magnitude"]):
        out.append({"mode": mode, "attack": a, "magnitude": m, "twin": roc_auc(cl.twin_none, g.twin_none), "arx": roc_auc(cl.arx, g.arx), "limits": roc_auc(cl.limits, g.limits)})
    o = pd.DataFrame(out); k = o.set_index(["attack", "magnitude"]).loc[KEY].reset_index()
    mean = k.groupby("mode")[["twin", "arx", "limits"]].mean().round(3); mean.to_csv(OUT_DIR / "calce_dynamic_mean_auc.csv")
    k[k["mode"] == "start"].round(2).to_csv(OUT_DIR / "calce_dynamic_start_auc.csv", index=False)
    pd.DataFrame([{"clean_cycles": int(len(cl)), "runs": int(d.run.nunique()), "median_fit_rmse_mV": float(cl.fit_rmse_mV.median())}]).to_csv(OUT_DIR / "calce_dynamic_counts.csv", index=False)
    print(mean.to_string()); print(k[k["mode"] == "start"].round(2).to_string(index=False))
else:
    print("no usable cycles")
(OUT_DIR / "stealth_tuned_report.md").write_text("\\n".join(["# Stealth drift tuned to the CUSUM threshold and the CALCE drive-cycle cell (Notebook 40)", "",
    "Chosen attacker rates (mV per cycle): " + json.dumps(chosen), "", "```", tab.round(3).to_string(index=False), "```", "",
    "CALCE dynamic cell mean AUC by onset:", "```", (mean.to_string() if len(d) else "none"), "```"]))
print("report written")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "40_stealth_cusum_and_drive_cell.ipynb")
print("wrote notebooks/40_stealth_cusum_and_drive_cell.ipynb")
