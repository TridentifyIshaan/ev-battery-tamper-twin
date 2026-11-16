"""Generate notebooks/28_adaptive_attackers.ipynb (runs locally on the real-data bundles)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Adaptive Attackers

The attacks of Notebooks 19 to 26 do not know the defence. This notebook adds three attackers who know more, and reports for each the smallest attack that is detected and the largest one that escapes:

* **OCV-consistent attacker.** Scales the current by (1 + eps) from the first sample and moves the voltage so that the falsified pair stays consistent with the falsified charge, using a *typical* open-circuit-voltage curve and ohmic resistance of the chemistry. The typical curve is the median of the twins of **training cells of the same dataset**, never the attacked cell's own twin. Gains of 0.5, 1, 2, 5, 10 and 25 %.
* **Stealth drift.** A voltage bias that starts at its per-cycle rate on the fifth cycle of a run and grows by the same amount on every later cycle, so the change between consecutive cycles stays small. Tested on the consecutive-cycle bundle, where the twin is refitted on the received history (naive), on cycles that passed detection (gated) or on clean history (oracle, not available in practice). Rates of 1, 2, 5, 10 and 25 mV per cycle.
* **Replay.** The voltage (replay V) or the voltage and current (replay V+I) of an earlier clean cycle of the same cell, stretched to the length of the evaluated cycle. The earlier cycle is the previous stored cycle (gap 1, which is one of the twin's two history cycles) or the cycle four stored positions earlier (gap 4).

Detectors: the onset-free twin score (Notebook 19) and the SoC check (Notebook 23), with the alarm thresholds saved by those notebooks (1 % false alarms on clean validation cycles), and a repeat check (closeness of the voltage to its nearest history cycle, threshold at 1 % false alarms on clean validation cycles). Test cells are scored once."""),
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
from battery_loader import adaptive as ad
from battery_loader.detect import roc_auc, threshold_at_fpr, sequence_scores
from battery_loader.twin import cell_cycles
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_adaptive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
THR_TWIN = json.loads((OUTPUTS / "m3_onset" / "onset_config.json").read_text())["thresholds"]
THR_BASE = json.loads((OUTPUTS / "m3_baselines" / "baseline_config.json").read_text())["thresholds"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
audit = pd.DataFrame(b.manifest["audit"])
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
def cells(split, ds):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and c.startswith(ds + "/") and c in STREAM_CELLS]
DATASETS = ("HUST", "XJTU")
print({ds: {s: len(cells(s, ds)) for s in ("train", "val", "test")} for ds in DATASETS})"""),
md("## 1. Typical cells of the chemistry (training cells only)"),
code("""typ = {}
for ds in DATASETS:
    tr = cells("train", ds)
    typ[ds] = ad.build_typical_cell(b.streams[b.streams.cell.isin(tr)], tr, TWIN_KW)
    print(ds, f"{len(tr)} training cells; typical R0 {typ[ds].r0 * 1000:.1f} mOhm; OCV {typ[ds].ocv[0]:.2f} to {typ[ds].ocv[-1]:.2f} V over {typ[ds].q_grid[-1]:.2f} Ah")"""),
md("## 2. OCV-consistent and replay attackers (stored cycles)"),
code("""def run(ds, split, **kw):
    cl = cells(split, ds)
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(ad.adaptive_cell_scores)(groups[c], c, typ[ds], TWIN_KW, **kw) for c in cl)
    return pd.DataFrame([r for p in parts for r in p])
t0 = time.time()
val = pd.concat([run(ds, "val", eps_list=(), replay_gaps=()) for ds in DATASETS])
THR = {}
for ds in DATASETS:
    THR[(ds, "twin")] = THR_TWIN[f"{ds}/twin"]
    THR[(ds, "soc_check")] = THR_BASE[f"{ds}/soc_check"]
    THR[(ds, "repeat")] = threshold_at_fpr(val[val.dataset == ds].repeat, 0.01)
print(f"validation clean cycles: {val.groupby('dataset').size().to_dict()} ({time.time() - t0:.0f} s)")
print({f"{k[0]}/{k[1]}": round(v, 2) for k, v in THR.items()})
test = pd.concat([run(ds, "test") for ds in DATASETS])
test.to_parquet(OUT_DIR / "adaptive_test_scores.parquet", index=False)
print(f"✓ {test.cell.nunique()} test cells, {(test.attack == 'clean').sum()} clean cycles, {len(test):,} rows ({time.time() - t0:.0f} s)")"""),
code("""DETS = ["twin", "soc_check", "repeat"]
rows = []
for ds, g in test.groupby("dataset"):
    cl = g[g.attack == "clean"]
    rows.append({"dataset": ds, "attack": "clean", "magnitude": 0.0, "n": len(cl),
                 **{f"{d}_rate": float((cl[d] > THR[(ds, d)]).mean()) for d in DETS},
                 "either_rate": float(((cl.twin > THR[(ds, "twin")]) | (cl.soc_check > THR[(ds, "soc_check")])).mean())})
    for (a, m), gg in g[g.attack != "clean"].groupby(["attack", "magnitude"]):
        rows.append({"dataset": ds, "attack": a, "magnitude": m, "n": len(gg),
                     **{f"{d}_auc": roc_auc(cl[d], gg[d]) for d in DETS},
                     **{f"{d}_rate": float((gg[d] > THR[(ds, d)]).mean()) for d in DETS},
                     "either_rate": float(((gg.twin > THR[(ds, "twin")]) | (gg.soc_check > THR[(ds, "soc_check")])).mean())})
det = pd.DataFrame(rows)
det.to_csv(OUT_DIR / "adaptive_test_detection.csv", index=False)
show = det.copy(); show["attack"] = show.attack + " " + show.magnitude.map("{:g}".format)
print(show.set_index(["dataset", "attack"])[[c for c in show if c.endswith("_auc") or c.endswith("_rate")]].round(2).to_string())
# smallest attack with detection rate above 50 %, per detector
sm = []
for (ds, a), g in det[det.attack.isin(["ocv_consistent_pct"])].groupby(["dataset", "attack"]):
    g = g.sort_values("magnitude")
    for d in DETS + ["either"]:
        ok = g[g[f"{d}_rate"] > 0.5]
        sm.append({"dataset": ds, "attack": a, "detector": d, "smallest_detected_pct": float(ok.magnitude.min()) if len(ok) else np.nan,
                   "largest_tested_pct": float(g.magnitude.max())})
sm = pd.DataFrame(sm); sm.to_csv(OUT_DIR / "adaptive_smallest_detected.csv", index=False)
print(); print(sm.to_string(index=False))"""),
md("## 3. Stealth drift (consecutive cycles)"),
code("""b2 = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit2 = pd.DataFrame(b2.manifest["audit"])
cons = set(audit2.loc[audit2.time_source.isin(["recorded", "recorded_stitched"]) & (audit2.runs_strictly_consecutive == True), "cell"])
def cells2(split, ds):
    return [c for c in b2.manifest["splits"].get(split, []) if c in cons and c.startswith(ds + "/")]
START, N_RUN = 4, 5
RATES = (1.0, 2.0, 5.0, 10.0, 25.0)
def _one(stream, cell, rate, gate):
    out = []
    for r, part in stream.groupby("run"):
        cyc = cell_cycles(part, cell)
        fam, mag, ramp = ("voltage_bias_mV", rate, rate) if rate else (None, 0.0, 0.0)
        rows = sequence_scores(cyc, cell, fam, mag, start=START, twin_kw=TWIN_KW, align="none",
                               gate_threshold=None if gate is None else gate[cell.split("/")[0]], ramp=ramp)
        out += [{**row, "run": int(r), "rate": rate, "unit": f"{cell}#{int(r)}"} for row in rows]
    return out
def run2(ds, split, rates, gate=None):
    cl = cells2(split, ds)
    groups = {c: g for c, g in b2.streams[b2.streams.cell.isin(cl)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c, r, gate) for c in cl for r in rates)
    return pd.DataFrame([r for p in parts for r in p])
t0 = time.time()
v0 = run2("HUST", "val", [0.0])
thr2 = {s: threshold_at_fpr(v0[s], 0.01) for s in ("oracle", "naive")}
gate = {"HUST": thr2["naive"]}
v1 = run2("HUST", "val", [0.0], gate)
thr2["gated"] = threshold_at_fpr(v1["gated"], 0.01)
t2 = run2("HUST", "test", [0.0] + list(RATES), gate)
t2.to_parquet(OUT_DIR / "stealth_test_scores.parquet", index=False)
print(f"✓ HUST: {t2.cell.nunique()} test cells, {t2.unit.nunique()} runs ({time.time() - t0:.0f} s); thresholds", {k: round(v, 1) for k, v in thr2.items()})"""),
code("""rows = []
for rate, g in t2.groupby("rate"):
    w = g[(g.position >= START) & (g.position < START + N_RUN)]
    for s in ("oracle", "naive", "gated"):
        hit = w.groupby("unit")[s].max() > thr2[s]
        first = w[w[s] > thr2[s]].groupby("unit").since_start.min()
        rows.append({"rate_mV_per_cycle": rate, "strategy": s, "runs": int(w.unit.nunique()), "share_runs_alarmed_in_5": float(hit.mean()),
                     "bias_at_5th_cycle_mV": 5 * rate, "median_first_alarm_cycle": float(first.median()) if len(first) else np.nan})
st = pd.DataFrame(rows); st.to_csv(OUT_DIR / "stealth_summary.csv", index=False)
print(st.round(3).to_string(index=False))"""),
md("## 4. Figure and report"),
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ds, st_ in zip(("HUST",), [st]):
    pass
g = det[(det.attack == "ocv_consistent_pct")]
for ds, ls in zip(DATASETS, ("-", "--")):
    gg = g[g.dataset == ds].sort_values("magnitude")
    axes[0].plot(gg.magnitude, gg.twin_rate, "C0" + ls, marker="o", label=f"twin ({ds})")
    axes[0].plot(gg.magnitude, gg.soc_check_rate, "C1" + ls, marker="s", label=f"SoC check ({ds})")
axes[0].set_xscale("log"); axes[0].set_xlabel("current gain of the OCV-consistent attacker (%)"); axes[0].set_ylabel("detection rate")
axes[0].axhline(0.5, color="0.6", lw=0.8); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3); axes[0].set_title("OCV-consistent attacker, stored cycles")
for s, c in zip(("oracle", "naive", "gated"), ("C2", "C3", "C0")):
    gg = st[st.strategy == s]
    axes[1].plot(gg.rate_mV_per_cycle, gg.share_runs_alarmed_in_5, c + "-o", label=s)
axes[1].set_xscale("log"); axes[1].set_xlabel("drift rate (mV per cycle)"); axes[1].set_ylabel("share of runs alarmed in 5 cycles")
axes[1].axhline(0.5, color="0.6", lw=0.8); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3); axes[1].set_title("Stealth drift, HUST consecutive cycles")
plt.tight_layout(); plt.savefig(OUT_DIR / "adaptive.png", dpi=150); plt.close()
display(Image(OUT_DIR / "adaptive.png"))
(OUT_DIR / "adaptive_config.json").write_text(json.dumps({"thresholds": {f"{k[0]}/{k[1]}": v for k, v in THR.items()},
    "stealth_thresholds": thr2, "eps_pct": [0.5, 1, 2, 5, 10, 25], "rates_mV_per_cycle": list(RATES), "start": START, "n_run": N_RUN,
    "typical_r0_mohm": {ds: typ[ds].r0 * 1000 for ds in DATASETS}}))
(OUT_DIR / "adaptive_report.md").write_text("\\n".join([
    "# Adaptive attackers (Notebook 28)", "",
    "Thresholds: saved onset-free twin and SoC-check thresholds (1 % false alarms on clean validation cycles); repeat check from clean validation cycles.", "",
    "## Stored cycles: AUC and detection rate", "```", show.set_index(["dataset", "attack"])[[c for c in show if c.endswith("_auc") or c.endswith("_rate")]].round(2).to_string(), "```", "",
    "## Smallest OCV-consistent gain detected in more than 50 % of cycles", "```", sm.to_string(index=False), "```", "",
    "## Stealth drift on consecutive cycles (HUST)", "```", st.round(3).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "adaptive_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "28_adaptive_attackers.ipynb")
print("wrote notebooks/28_adaptive_attackers.ipynb")
