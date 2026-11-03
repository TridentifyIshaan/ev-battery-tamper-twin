"""Generate notebooks/26_persistent_attack_consecutive_cycles.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Persistent Attacks and the Twin Refit on Consecutive Cycles

Notebook 20 tested the refit strategies on stored cycles spread over each cell's life, so two neighbouring stored cycles were often hundreds of cycles apart and ageing between them was large. The gated refit locked out and the anchor twin drifted, and the question was whether that came from the far-apart cycles. This notebook repeats Notebook 20 on the consecutive-cycle bundle exported by Notebook 21: six runs of ten consecutive cycles per cell, spread over its life. Only cells whose runs are strictly consecutive in cycle number are used. Each run is treated as its own sequence.

Within each run an attack starts at the 5th regular cycle (position 4) and stays on for every later cycle, over the whole cycle (a drift is already at its final value). Each cycle is scored with the onset-free twin score of Notebook 19 (reference from the history cycles, whole cycle scored), with the history chosen by one of these strategies:

* **oracle**: clean versions of the previous cycles (the assumption of Notebooks 14 and 19; not available in practice);
* **naive**: the previous cycles as received;
* **gated**: the most recent received cycles that passed detection (score at or below the single-cycle threshold);
* **anchor**: a twin fitted once on the cell's first two regular cycles and never refitted;
* **gated + anchor**: alarm if either the gated or the anchor score exceeds its threshold (each at 0.5 % false alarms).

The anchor twin is fitted on the first two cycles of the run, so it is at most nine cycles old. Thresholds (1 % false alarms) are set on clean runs of validation cells; test cells are scored once."""),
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
from battery_loader.detect import sequence_scores, threshold_at_fpr, _cusum_max
from battery_loader.twin import cell_cycles
BUNDLE = Path(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_persistent_runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
ALIGN = json.loads((OUTPUTS / "m3_onset" / "onset_config.json").read_text())["align"]     # chosen in Notebook 19
START, N_RUN = 4, 5
KEY = [("voltage_bias_mV", 25), ("voltage_bias_mV", 50), ("voltage_drift_mV", 50), ("current_gain_pct", 5),
       ("current_gain_pct", 10), ("current_offset_pct", 2), ("coordinated_pct", 5), ("coordinated_pct", 10),
       ("voltage_freeze", 1)]
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
STREAM_CELLS = set(b.streams.cell.unique())
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"])
                     & (audit.runs_strictly_consecutive == True), "cell"])
def cells(split):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and c.split("/")[0] in ("HUST", "XJTU")
            and c in STREAM_CELLS]
print(f"✓ align={ALIGN}; val {len(cells('val'))}, test {len(cells('test'))} timed HUST/XJTU cells with consecutive runs; "
      f"{N_JOBS} workers")"""),
code("""def _one(stream, cell, runs, gate):
    out = []
    for r, part in stream.groupby("run"):
        cyc = cell_cycles(part, cell)
        for fam, mag in runs:
            rows = sequence_scores(cyc, cell, fam, mag, start=START, twin_kw=TWIN_KW, align=ALIGN,
                                   gate_threshold=None if gate is None else gate[cell.split("/")[0]])
            out += [{**row, "run": int(r), "unit": f"{cell}#{int(r)}"} for row in rows]
    return out

def run(cell_list, runs, gate=None):
    groups = {c: g for c, g in b.streams[b.streams.cell.isin(cell_list)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(_one)(groups[c], c, runs, gate) for c in cell_list)
    return pd.DataFrame([r for p in parts for r in p])

def windows(df, col, stats):
    \"\"\"One-sided CUSUM of standardised scores over the N_RUN positions from START (one value per run).\"\"\"
    out = []
    for (unit, ds, a, m), g in df.groupby(["unit", "dataset", "attack", "magnitude"]):
        g = g[(g.position >= START) & (g.position < START + N_RUN)].sort_values("position")
        if len(g) < N_RUN:
            continue
        med, mad = stats[(ds, col)]
        acc = best = 0.0
        for v in (g[col].to_numpy(float) - med) / mad:
            acc = max(0.0, acc + v - 0.5)
            best = max(best, acc)
        out.append({"unit": unit, "dataset": ds, "attack": a, "magnitude": m, "score": best})
    return pd.DataFrame(out)"""),
md("## 1. Validation: thresholds from clean runs"),
code("""t0 = time.time()
v0 = run(cells("val"), [(None, 0.0)])
thr = {(ds, s): threshold_at_fpr(g[s], 0.01) for ds, g in v0.groupby("dataset") for s in ("oracle", "naive", "anchor")}
gate = {ds: thr[(ds, "naive")] for ds in v0.dataset.unique()}
val = run(cells("val"), [(None, 0.0)], gate)
for ds, g in val.groupby("dataset"):
    thr[(ds, "gated")] = threshold_at_fpr(g["gated"], 0.01)
    for s in ("gated", "anchor"):
        thr[(ds, s + "_half")] = threshold_at_fpr(g[s], 0.005)
STRATS = ["oracle", "naive", "gated", "anchor"]
stats = {}
for ds, g in val.groupby("dataset"):
    for s in STRATS:
        x = g[s].to_numpy(float); med = float(np.median(x))
        stats[(ds, s)] = (med, max(1.4826 * float(np.median(np.abs(x - med))), 1e-6))
thr_run = {}
for s in STRATS:
    w = windows(val, s, stats)
    for ds, g in w.groupby("dataset"):
        thr_run[(ds, s)] = threshold_at_fpr(g.score, 0.01)
print(f"validation: {val.cell.nunique()} cells, {val.unit.nunique()} runs, {len(val)} clean positions ({time.time() - t0:.0f} s)")
print(pd.Series({f"{k[0]}/{k[1]}": round(v, 2) for k, v in thr.items()}).to_string())"""),
md("## 2. Held-out test cells: persistent attacks"),
code("""t0 = time.time()
test = run(cells("test"), [(None, 0.0)] + KEY, gate)
test.to_parquet(OUT_DIR / "persistent_test_scores.parquet", index=False)
print(f"✓ {test.cell.nunique()} test cells, {test.unit.nunique()} runs, {len(test):,} scored positions ({time.time() - t0:.0f} s)")

def alarms(df):
    ds = df.dataset
    a = {s: df[s] > ds.map(lambda d: thr[(d, s)]) for s in STRATS}
    a["gated+anchor"] = (df["gated"] > ds.map(lambda d: thr[(d, "gated_half")])) | \\
                        (df["anchor"] > ds.map(lambda d: thr[(d, "anchor_half")]))
    return pd.DataFrame(a)
ALL = STRATS + ["gated+anchor"]
al = pd.concat([test[["unit", "cell", "dataset", "attack", "magnitude", "position", "since_start", "attacked"]], alarms(test)], axis=1)

# single-cycle detection by cycles since the attack started (clean runs at the same positions = false alarms)
by_pos = al[al.since_start.between(0, 9)].groupby(["dataset", "attack", "magnitude", "since_start"])[ALL].mean().reset_index()
by_pos.to_csv(OUT_DIR / "persistent_by_position.csv", index=False)

# detected within the first N_RUN attacked cycles (any single-cycle alarm), and N_RUN-cycle CUSUM
first = al[al.since_start.between(0, N_RUN - 1)].groupby(["unit", "dataset", "attack", "magnitude"])[ALL].any().reset_index()
within = first.groupby(["dataset", "attack", "magnitude"])[ALL].mean()
runs = []
for s in STRATS:
    w = windows(test, s, stats)
    w["alarm"] = w.score > w.dataset.map(lambda d: thr_run[(d, s)])
    runs.append(w.groupby(["dataset", "attack", "magnitude"]).alarm.mean().rename(s))
cusum5 = pd.concat(runs, axis=1)
summary = within.add_suffix(" any-of-5").join(cusum5.add_suffix(" CUSUM-5")).reset_index()
summary.to_csv(OUT_DIR / "persistent_summary.csv", index=False)
lock = test[(test.attack == "clean")].groupby("unit").accepted.apply(lambda a: (~a.astype(bool)).sum())
gated_thr = {d: round(thr[(d, "gated")], 1) for d in sorted(test.dataset.unique())}
print(f"gated refit, clean runs: {int((lock > 0).sum())} of {len(lock)} runs rejected at least one clean cycle; "
      f"thresholds gated {gated_thr}, naive {dict((d, round(thr[(d, 'naive')], 1)) for d in gated_thr)}, "
      f"anchor {dict((d, round(thr[(d, 'anchor')], 1)) for d in gated_thr)}")
print("Share of runs detected (clean = false alarms):")
print(summary.round(2).to_string(index=False))"""),
md("## 3. Figure and report"),
code("""fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
show = [("voltage_bias_mV", 25), ("current_gain_pct", 5), ("coordinated_pct", 5)]
for row, ds in enumerate(("HUST", "XJTU")):
    for col, (a, m) in enumerate(show):
        ax = axes[row, col]
        g = by_pos[(by_pos.dataset == ds) & (by_pos.attack == a) & (by_pos.magnitude == m)]
        c = by_pos[(by_pos.dataset == ds) & (by_pos.attack == "clean")]
        for s, st in zip(ALL, ["k-o", "C3-s", "C0-^", "C2-v", "C1-D"]):
            ax.plot(g.since_start, 100 * g[s], st, ms=4, label=s)
        ax.plot(c.since_start, 100 * c["naive"], ":", color="0.5", label="clean (naive)")
        ax.set_title(f"{ds}: {a.split('_')[0]} {a.split('_')[1]} {m:g}"); ax.grid(alpha=0.3)
        ax.set_xlabel("consecutive cycles since attack start")
axes[0, 0].set_ylabel("cycles flagged (%)"); axes[1, 0].set_ylabel("cycles flagged (%)")
axes[0, 2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "persistent_by_position.png", dpi=150); plt.close()
display(Image(OUT_DIR / "persistent_by_position.png"))
(OUT_DIR / "persistent_config.json").write_text(json.dumps({"align": ALIGN, "start": START, "n_run": N_RUN,
    "thresholds": {f"{k[0]}/{k[1]}": v for k, v in thr.items()}, "run_thresholds": {f"{k[0]}/{k[1]}": v for k, v in thr_run.items()}}))
(OUT_DIR / "persistent_report.md").write_text("\\n".join([
    "# Persistent attacks and the twin refit on consecutive cycles (Notebook 26)", "",
    f"Consecutive-cycle bundle: {test.cell.nunique()} test cells, {test.unit.nunique()} runs of up to 10 consecutive cycles.",
    f"Attack from regular position {START} of each run on; onset-free twin score (align `{ALIGN}`); thresholds at 1 % false alarms on clean validation runs.",
    "`any-of-5`: share of runs with at least one single-cycle alarm in the first 5 attacked cycles; `CUSUM-5`: 5-cycle CUSUM.",
    "Rows with attack `clean` give the corresponding false-alarm rates.", "", "```", summary.round(3).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "persistent_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "26_persistent_attack_consecutive_cycles.ipynb")
print("wrote notebooks/26_persistent_attack_consecutive_cycles.ipynb")
