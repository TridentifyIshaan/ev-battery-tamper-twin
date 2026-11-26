"""Generate notebooks/48_long_drift_and_full_life_refit.ipynb (runs locally on the Notebook 42 long bundles)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# The 25-Cycle Stealth Drift and the Gated Refit over a Full Life

Faculty review of Draft 11, comments 21 and 8. Both need longer consecutive runs than the 10-cycle runs of the main bundle; Notebook 42 exported them on Kaggle.

**Part A, the stealth drift over 25 cycles** (`real_bundle_long`: 3 runs of 30 consecutive cycles per HUST and XJTU validation and test cell). A voltage bias that grows by a fixed rate every cycle (1, 2, 3, 5 mV per cycle) starts at position 4 and lasts to the end of the run, so after 25 cycles it reaches 25, 50, 75 and 125 mV. Four ways to keep the twin's reference:
* **naive**: refitted on the two previous cycles as received (drags along with the drift);
* **gated**: refitted only on cycles that passed detection;
* **recover**: gated, plus the recovery rule below;
* **anchor**: fitted once on the run's first two cycles and never refitted.

**Part B, the gated refit over a full life** (`real_bundle_tierc_life`: the 60 Tier C cells, up to 800 consecutive cycles from the start of life, never attacked). Genuine ageing slowly moves a cell away from its reference; a gated twin that rejects every cycle that looks different stops refitting (**lock-out**) and then alarms on every later cycle. **Recovery rule:** after K consecutive rejected cycles, accept the latest two received cycles as the new reference and record a re-baseline event (K = 3, 5, 10). The cost is that an attacker who keeps a cell rejected for K cycles gets re-baselined in; Part A measures that cost on the drift.

Thresholds: every strategy at 1 % false alarms per cycle on clean validation runs of the same dataset (HUST, XJTU); Tier C uses the stricter of the two (pooled), as in Notebook 46."""),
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
from battery_loader.detect import sequence_scores, threshold_at_fpr
from battery_loader.twin import cell_cycles
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_long"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
START, K_MAIN = 4, 5
RATES = (0.0, 1.0, 2.0, 3.0, 5.0)
STR = ["naive", "gated", "recover", "anchor"]
long_b = load_bundle(OUTPUTS / "real_bundle_long")
life_b = load_bundle(OUTPUTS / "real_bundle_tierc_life")
def cells(b, split, ds=None):
    return [c for c in b.manifest["splits"].get(split, []) if ds is None or c.startswith(ds + "/")]
print({s: {ds: len(cells(long_b, s, ds)) for ds in ("HUST", "XJTU")} for s in ("val", "test")}, "| Tier C:", len(cells(life_b, "control")),
      "| twin:", TWIN_KW)"""),
md("## Part A.1: thresholds from clean validation runs"),
code("""def _runs(stream, cell, rate, gate, k):
    out = []
    for r, part in stream.groupby("run"):
        fam, mag, ramp = ("voltage_bias_mV", rate, rate) if rate else (None, 0.0, 0.0)
        rows = sequence_scores(cell_cycles(part, cell), cell, fam, mag, start=START, twin_kw=TWIN_KW, align="none",
                               gate_threshold=gate, ramp=ramp, recover_after=k if gate is not None else None)
        out += [{**row, "run": int(r), "rate": rate, "unit": f"{cell}#{int(r)}"} for row in rows]
    return out
def run_long(split, ds, rates, gate, k=K_MAIN):
    cl = cells(long_b, split, ds); groups = {c: g for c, g in long_b.streams[long_b.streams.cell.isin(cl)].groupby("cell")}
    return pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(_runs)(groups[c], c, r_, gate, k) for c in cl for r_ in rates)
                         for r in p])
t0 = time.time()
GATE, THR, VAL = {}, {}, {}
for ds in ("HUST", "XJTU"):
    v0 = run_long("val", ds, [0.0], None)
    GATE[ds] = threshold_at_fpr(v0["naive"], 0.01)
    VAL[ds] = run_long("val", ds, [0.0], GATE[ds])
    for s in STR:
        THR[(ds, s)] = threshold_at_fpr(VAL[ds][s], 0.01)
for s in STR:
    THR[("pooled", s)] = max(THR[("HUST", s)], THR[("XJTU", s)])
GATE["pooled"] = max(GATE["HUST"], GATE["XJTU"])
print(f"({time.time() - t0:.0f} s) gate:", {k: round(v, 2) for k, v in GATE.items()})
print("1 % thresholds:", {f"{a}/{b_}": round(v, 2) for (a, b_), v in THR.items()})
# the anchor's clean false alarms grow along the run as the cell ages away from it
for ds, v in VAL.items():
    pos = v.assign(block=pd.cut(v.position, [0, 9, 19, 30], labels=["2-9", "10-19", "20-29"]))
    print(ds, "clean validation false alarms by position:",
          {s: pos.groupby("block")[s].apply(lambda x: round(float((x > THR[(ds, s)]).mean()), 3)).to_dict() for s in STR})"""),
md("## Part A.2: test runs under the drift (and clean)"),
code("""t0 = time.time()
test = pd.concat([run_long("test", ds, list(RATES), GATE[ds]).assign(group=ds) for ds in ("HUST", "XJTU")])
test.to_parquet(OUT_DIR / "long_drift_test_scores.parquet", index=False)
print(f"({time.time() - t0:.0f} s) {len(test)} rows, {test.unit.nunique()} runs")
rows = []
for (ds, rate), g in test.groupby(["group", "rate"]):
    for s in STR:
        alarm = g[s] > THR[(ds, s)]
        win = g.assign(alarm=alarm)[g.position >= START]
        first = win[win.alarm].groupby("unit").position.min() - START
        per_unit = win.groupby("unit").alarm.any()
        rows.append({"dataset": ds, "rate_mV_per_cycle": rate, "strategy": s, "runs": int(per_unit.size),
                     "bias_after_25_mV": 25 * rate,
                     "runs_detected": float(per_unit.mean()),
                     "median_cycles_to_alarm": float(first.median()) if len(first) else np.nan,
                     "share_attacked_cycles_alarmed": float(win.alarm.mean()),
                     "rebaselines_per_run": float(g.groupby("unit").recovered.sum().mean()) if s == "recover" else np.nan})
drift = pd.DataFrame(rows); drift.to_csv(OUT_DIR / "long_drift.csv", index=False)
pd.set_option("display.width", 250)
print("rate 0 = clean runs: 'runs_detected' is then the share of clean runs with at least one false alarm")
print(drift.round(3).to_string(index=False))"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, ds in zip(axes, ("HUST", "XJTU")):
    for k, s in enumerate(STR):
        g = test[(test.group == ds) & (test.rate == 3.0) & (test.position >= 2)]
        frac = g.assign(a=g[s] > THR[(ds, s)]).groupby("position").a.mean()
        ax.plot(frac.index - START, frac.values, marker=".", color=f"C{k}", label=s)
        c = test[(test.group == ds) & (test.rate == 0.0) & (test.position >= 2)]
        fc = c.assign(a=c[s] > THR[(ds, s)]).groupby("position").a.mean()
        ax.plot(fc.index - START, fc.values, ls=":", color=f"C{k}")
    ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("cycles since the drift started (3 mV per cycle)")
    ax.set_ylabel("share of runs alarmed (dotted: clean runs)"); ax.set_title(ds); ax.grid(alpha=0.3); ax.set_ylim(-0.03, 1.03)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "long_drift.png", dpi=150); plt.close(); display(Image(OUT_DIR / "long_drift.png"))"""),
md("""## Part B: gated refit over a full life (Tier C, clean), with and without the recovery rule

Per cycle: false alarm of each strategy at the pooled 1 % threshold; for the gated twin, the share of cycles spent **locked out** (in a stretch of 10 or more consecutive rejections) and whether it is locked out at the end of the life; for the recovery rule, re-baseline events per 100 cycles."""),
code("""def _life(stream, cell, k, gate):
    rows = sequence_scores(cell_cycles(stream, cell), cell, None, 0.0, start=10 ** 9, twin_kw=TWIN_KW, align="none",
                           gate_threshold=gate, recover_after=k)
    return [{**r, "k": k} for r in rows]
t0 = time.time()
LIFE_CELLS = cells(life_b, "control")
groups = {c: g for c, g in life_b.streams.groupby("cell")}
# two gates: the pooled one (the stricter of the HUST and XJTU 1 % thresholds = XJTU's, which is loose), and HUST's strict
# gate, under which genuine ageing can lock the twin out; the thresholds for the alarms follow the gate
GATES = {"pooled gate": ("pooled", GATE["pooled"]), "strict (HUST) gate": ("HUST", GATE["HUST"])}
lives = []
for gname, (tkey, gval) in GATES.items():
    lives.append(pd.DataFrame([r for p in Parallel(n_jobs=N_JOBS)(delayed(_life)(groups[c], c, k, gval)
                               for c in LIFE_CELLS for k in (3, 5, 10)) for r in p]).assign(gate=gname, tkey=tkey))
life = pd.concat(lives)
life.to_parquet(OUT_DIR / "tierc_life_scores.parquet", index=False)
print(f"({time.time() - t0:.0f} s) {len(life)} rows, {life.cell.nunique()} cells")
def lock_share(acc, min_len=10):
    run, locked = 0, np.zeros(len(acc), bool)
    for j, a in enumerate(acc):
        run = 0 if a else run + 1
        if run >= min_len:
            locked[j - min_len + 1:j + 1] = True
    return locked
rows = []
for gname, lg in life.groupby("gate", sort=False):
    tkey = lg.tkey.iloc[0]; gval = GATES[gname][1]
    base = lg[lg.k == 3]                  # naive, gated and anchor do not depend on K
    for ds, g in base.groupby("dataset"):
        com = {"gate": gname, "dataset": ds, "cells": g.cell.nunique(), "cycles": len(g)}
        lk = [lock_share(gg.sort_values("position").accepted.to_numpy()) for _, gg in g.groupby("cell")]
        rows.append({**com, "strategy": "naive", "false_alarm": float((g.naive > THR[(tkey, "naive")]).mean())})
        rows.append({**com, "strategy": "anchor", "false_alarm": float((g.anchor > THR[(tkey, "anchor")]).mean())})
        rows.append({**com, "strategy": "gated", "false_alarm": float((g.gated > THR[(tkey, "gated")]).mean()),
                     "locked_out_share": float(np.concatenate(lk).mean()), "cells_locked_at_end": float(np.mean([x[-1] for x in lk]))})
        for k, gk in lg[lg.dataset == ds].groupby("k"):
            lkr = [lock_share((gg.sort_values("position").recover <= gval).to_numpy()) for _, gg in gk.groupby("cell")]
            rows.append({**com, "strategy": f"recover K={k}", "false_alarm": float((gk.recover > THR[(tkey, "recover")]).mean()),
                         "locked_out_share": float(np.concatenate(lkr).mean()), "cells_locked_at_end": float(np.mean([x[-1] for x in lkr])),
                         "rebaselines_per_100_cycles": 100 * float(gk.recovered.mean())})
lifet = pd.DataFrame(rows); lifet.to_csv(OUT_DIR / "tierc_life.csv", index=False)
print(lifet.round(4).to_string(index=False))"""),
md("## Part B.2: what the recovery rule costs against the drift (Part A test runs, K = 3, 5, 10)"),
code("""t0 = time.time()
rows = []
for k in (3, 10):
    tk = pd.concat([run_long("test", ds, [2.0, 3.0], GATE[ds], k).assign(group=ds) for ds in ("HUST", "XJTU")])
    for (ds, rate), g in tk.groupby(["group", "rate"]):
        win = g[g.position >= START]
        rows.append({"dataset": ds, "rate_mV_per_cycle": rate, "K": k,
                     "runs_detected": float((win.recover > THR[(ds, "recover")]).groupby(win.unit).any().mean()),
                     "share_attacked_cycles_alarmed": float((win.recover > THR[(ds, "recover")]).mean()),
                     "rebaselines_per_run": float(g.groupby("unit").recovered.sum().mean())})
d5 = drift[(drift.strategy == "recover") & drift.rate_mV_per_cycle.isin([2.0, 3.0])]
rows += [{"dataset": r.dataset, "rate_mV_per_cycle": r.rate_mV_per_cycle, "K": K_MAIN, "runs_detected": r.runs_detected,
          "share_attacked_cycles_alarmed": r.share_attacked_cycles_alarmed, "rebaselines_per_run": r.rebaselines_per_run} for r in d5.itertuples()]
cost = pd.DataFrame(rows).sort_values(["dataset", "rate_mV_per_cycle", "K"]); cost.to_csv(OUT_DIR / "recovery_cost.csv", index=False)
print(f"({time.time() - t0:.0f} s)"); print(cost.round(3).to_string(index=False))
(OUT_DIR / "long_config.json").write_text(json.dumps({"twin_kw": TWIN_KW, "start": START, "rates": RATES, "k_main": K_MAIN,
    "gate": GATE, "thresholds": {f"{a}/{b_}": v for (a, b_), v in THR.items()}}, indent=1, default=float))
(OUT_DIR / "long_report.md").write_text("\\n".join([
    "# 25-cycle stealth drift and full-life gated refit (Notebook 48)", "",
    "## Part A: drift on 30-cycle runs (rate 0 = clean runs; runs_detected is then the share of clean runs with any false alarm)",
    "```", drift.round(3).to_string(index=False), "```", "",
    "## Part B: Tier C full life, clean (1 % thresholds of the gate's dataset: pooled or HUST)", "```", lifet.round(4).to_string(index=False), "```", "",
    "## Cost of the recovery rule against the drift", "```", cost.round(3).to_string(index=False), "```"]))
print("✓ report:", OUT_DIR / "long_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "48_long_drift_and_full_life_refit.ipynb")
print("wrote notebooks/48_long_drift_and_full_life_refit.ipynb")
