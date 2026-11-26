"""Generate notebooks/44_archive_repeat_and_anchor_drift.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Closing Two Escapes: Old Replays and the Stealth Drift

Faculty review of Draft 11: two attacks escape, but could be closed with tools the framework already has.

**Part 1: replays of older cycles.** The repeat check of Notebook 28 compares a cycle only with the twin's two history cycles, so a replay of a cycle from four cycles earlier passed. Here every cycle a cell delivers is kept as a fingerprint (voltage resampled to 256 points over normalised time) and each new cycle is compared with **all** stored fingerprints of the cell, by distance (smallest mean |dV|; not the median, because late-life cycles hold a constant voltage for over half the cycle) and by correlation (largest correlation of the sample-to-sample voltage changes). Replays: the voltage (replay V) or voltage and current (replay V+I) of the cycle received *gap* cycles earlier (1, 4, 10, 24; runs are taken in order, so gaps of 10 or more reach back into earlier runs of the cell, months earlier in its life), mapped onto the received cycle's timestamps by normalised time, and an adaptive replay that adds 2 mV of white noise to the replayed voltage. False alarms are measured on clean cycles of HUST and XJTU test cells and of all Tier C cells.

**Part 2: the anchor twin against the stealth drift.** Notebook 40 tuned a voltage drift that grows by a fixed amount per cycle so that it stays under the five-cycle CUSUM of the refitted twin. The anchor twin (fitted once on the first two cycles of the run, never refitted) is not dragged along by the drift, so the full accumulated bias appears in its residual. Runs here are ten consecutive cycles, the attack starts at position 4 and lasts 5 cycles, so the bias reaches 5 × rate; the 25-cycle case (50 to 75 mV) needs longer runs (Kaggle export, Notebook 42).

Thresholds at 1 % false alarms on clean validation cycles (Part 1, per dataset; Tier C uses the stricter of HUST and XJTU) or runs (Part 2)."""),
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
from battery_loader.adaptive import RepeatArchive, repeat_score, replay_onto
from battery_loader.detect import sequence_scores, threshold_at_fpr
from battery_loader.twin import cell_cycles
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_repeat_anchor"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, ds=None):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and (ds is None or c.startswith(ds + "/"))
            and not c.startswith("XJTU/RW_")]
GAPS = (1, 4, 10, 24)
print({s: {ds: len(cells(s, ds)) for ds in ("HUST", "XJTU")} for s in ("val", "test")}, "Tier C:", len(cells("control")), f"{N_JOBS} workers")"""),
md("## Part 1: archive repeat check"),
code("""def _replay_cell(stream, cell):
    seq = []                                   # the cell's cycles in the order received (runs in order)
    for r, part in stream.groupby("run", sort=True):
        cyc = cell_cycles(part, cell)
        seq += [(int(r), k, cyc[k][:3]) for k in sorted(cyc)
                if len(cyc[k][0]) >= 40 and np.isfinite(cyc[k][1]).all() and np.isfinite(cyc[k][2]).all()]
    arch = RepeatArchive(); rows = []
    rng = np.random.default_rng(zlib.crc32(cell.encode()))
    for p, (r, k, (t, v, i)) in enumerate(seq):
        if p >= 2:
            base = {"cell": cell, "dataset": cell.split("/")[0], "run": r, "cycle": k, "position": p}
            hist = [seq[p - 2][2], seq[p - 1][2]]
            def score(vv, kind, gap):
                rows.append({**base, "attack": kind, "gap": gap, **{f"archive_{m}": s for m, s in arch.scores(t, vv).items()},
                             "two_cycle": repeat_score(hist, vv)})
            score(v, "clean", 0)
            for g in GAPS:
                if p - g < 0:
                    continue
                rv, _ = replay_onto(seq[p - g][2], t)
                score(rv, "replay", g)
                score(rv + rng.normal(0.0, 0.002, len(rv)), "replay+2mV noise", g)
        arch.add(t, v)
    return rows
def run1(cl):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    return pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(_replay_cell)(groups[c], c) for c in cl) for r in p])
t0 = time.time()
rv = run1(cells("val", "HUST") + cells("val", "XJTU")); rt = run1(cells("test", "HUST") + cells("test", "XJTU")); rc = run1(cells("control"))
for name, df in (("val", rv), ("test", rt), ("tier_c", rc)):
    df.to_parquet(OUT_DIR / f"repeat_{name}_scores.parquet", index=False)
print(f"scored ({time.time() - t0:.0f} s): {len(rv)} val, {len(rt)} test, {len(rc)} Tier C rows")
CHECKS = ["two_cycle", "archive_distance", "archive_correlation"]
THR = {(ds, c): threshold_at_fpr(g[g.attack == "clean"][c], 0.01) for ds, g in rv.groupby("dataset") for c in CHECKS}
THR_C = {c: max(THR[("HUST", c)], THR[("XJTU", c)]) for c in CHECKS}
rows = []
for ds, g in rt.groupby("dataset"):
    for c in CHECKS:
        cl = g[g.attack == "clean"]
        rows.append({"dataset": ds, "check": c, "attack": "clean", "gap": 0, "rate": float((cl[c] > THR[(ds, c)]).mean()), "n": len(cl)})
        for (a, gap), gg in g[g.attack != "clean"].groupby(["attack", "gap"]):
            rows.append({"dataset": ds, "check": c, "attack": a, "gap": gap, "rate": float((gg[c] > THR[(ds, c)]).mean()), "n": len(gg)})
for ds, g in rc[rc.attack == "clean"].groupby("dataset"):
    for c in CHECKS:
        rows.append({"dataset": "Tier C " + ds, "check": c, "attack": "clean", "gap": 0, "rate": float((g[c] > THR_C[c]).mean()), "n": len(g)})
rep = pd.DataFrame(rows); rep.to_csv(OUT_DIR / "repeat_rates.csv", index=False)
wide = rep.pivot_table(index=["dataset", "attack", "gap"], columns="check", values="rate")[CHECKS]
print(wide.round(3).to_string())"""),
md("## Part 2: anchor twin against the stealth drift (HUST, 10-cycle runs)"),
code("""START, N_RUN = 4, 5
RATES = (0.0, 1.0, 2.0, 3.0, 5.0)
def _drift(stream, cell, rate, gate):
    out = []
    for r, part in stream.groupby("run"):
        fam, mag, ramp = ("voltage_bias_mV", rate, rate) if rate else (None, 0.0, 0.0)
        rows = sequence_scores(cell_cycles(part, cell), cell, fam, mag, start=START, twin_kw=TWIN_KW, align="none",
                               gate_threshold=gate, ramp=ramp)
        out += [{**row, "run": int(r), "rate": rate, "unit": f"{cell}#{int(r)}"} for row in rows]
    return out
def run2(split, rates, gate):
    cl = cells(split, "HUST"); groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    return pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(_drift)(groups[c], c, r_, gate) for c in cl for r_ in rates) for r in p])
cfg40 = json.loads((OUTPUTS / "m3_stealth_tuned" / "stealth_tuned_config.json").read_text())
t0 = time.time()
v0 = run2("val", [0.0], None); thr_single = threshold_at_fpr(v0["naive"], 0.01)
vg = run2("val", [0.0], thr_single)
STR = ["naive", "gated", "anchor"]
def cusum5(df, col, stats):
    med, mad = stats; out = []
    for (unit, rate), g in df.groupby(["unit", "rate"]):
        g = g[(g.position >= START) & (g.position < START + N_RUN)].sort_values("position")
        if len(g) < N_RUN:
            continue
        acc = best = 0.0
        for x in (g[col].to_numpy(float) - med) / mad:
            acc = max(0.0, acc + x - 0.5); best = max(best, acc)
        out.append({"unit": unit, "rate": rate, "score": best, "last": float(g[col].iloc[-1])})
    return pd.DataFrame(out)
stats, thr5, thr1 = {}, {}, {}
for s in STR:
    x = vg[s].to_numpy(float); med = float(np.median(x)); stats[s] = (med, max(1.4826 * float(np.median(np.abs(x - med))), 1e-6))
    thr5[s] = threshold_at_fpr(cusum5(vg, s, stats[s]).score, 0.01); thr1[s] = threshold_at_fpr(vg[s], 0.01)
test = run2("test", list(RATES), thr_single); test.to_parquet(OUT_DIR / "anchor_drift_test_scores.parquet", index=False)
rows = []
for s in STR:
    c5 = cusum5(test, s, stats[s])
    for rate in RATES:
        g = c5[c5.rate == rate]
        att = test[(test.rate == rate) & (test.position >= START) & (test.position < START + N_RUN)]
        rows.append({"strategy": s, "rate_mV_per_cycle": rate, "runs": len(g), "bias_at_end_mV": N_RUN * rate,
                     "share_runs_cusum5": float((g.score > thr5[s]).mean()),
                     "share_cycles_single": float((att[s] > thr1[s]).mean())})
drift = pd.DataFrame(rows); drift.to_csv(OUT_DIR / "anchor_drift.csv", index=False)
print(f"({time.time() - t0:.0f} s) attacker's rates chosen in Notebook 40: {cfg40['chosen_rate']}")
print(drift.round(3).to_string(index=False))"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, ds in zip(axes, ("HUST", "XJTU")):
    g = rep[(rep.dataset == ds) & (rep.attack != "clean")]
    for k, c in enumerate(CHECKS):
        for a, ls in (("replay", "-"), ("replay+2mV noise", "--")):
            gg = g[(g.check == c) & (g.attack == a)].sort_values("gap")
            ax.plot(gg.gap, gg.rate, ls, marker="o", color=f"C{k}", label=f"{c} ({a})")
    ax.set_xscale("log"); ax.set_xticks(GAPS); ax.set_xticklabels(GAPS); ax.set_xlabel("replay gap (cycles back)")
    ax.set_ylabel("share of replays flagged"); ax.set_title(ds); ax.grid(alpha=0.3); ax.set_ylim(-0.03, 1.03)
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "repeat_by_gap.png", dpi=150); plt.close(); display(Image(OUT_DIR / "repeat_by_gap.png"))
(OUT_DIR / "repeat_anchor_config.json").write_text(json.dumps({"repeat_thresholds": {f"{d}/{c}": v for (d, c), v in THR.items()},
    "repeat_thresholds_tier_c": THR_C, "gaps": GAPS, "anchor": {"start": START, "n_run": N_RUN, "rates": RATES, "thr5": thr5, "thr1": thr1}}, indent=1))
(OUT_DIR / "repeat_anchor_report.md").write_text("\\n".join([
    "# Archive repeat check and the anchor twin against the stealth drift (Notebook 44)", "",
    "## Part 1: share flagged (test cells; clean rows are false alarms; Tier C at the stricter HUST/XJTU threshold)", "```", wide.round(3).to_string(), "```", "",
    "## Part 2: stealth drift on HUST test runs (attack from position 4 for 5 cycles)", "```", drift.round(3).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "repeat_anchor_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "44_archive_repeat_and_anchor_drift.ipynb")
print("wrote notebooks/44_archive_repeat_and_anchor_drift.ipynb")
