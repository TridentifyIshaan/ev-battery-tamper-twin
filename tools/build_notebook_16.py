"""Generate notebooks/16_m6_real_repair.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# M6 v2: Reconstructing Missing or Corrupted Voltage on Real Recordings

A stretch of the voltage channel (60 s to 30 min, starting at 40 % of the cycle) is treated as lost or quarantined, and rebuilt from the surviving current with:

* **Linear interpolation** across the gap (uses the readings on both sides);
* **Hold last value**;
* **Twin (causal)** — the cell's own physics twin (Notebook 14), aligned on the data before the gap, predicts the gap from current alone (usable live);
* **Twin, bridged** — the twin prediction with a linear correction so it meets the good readings at both ends (uses both sides, like interpolation).

Every repaired sample is flagged `is_repaired`. Test cells only (timed datasets); twin settings as chosen on validation in Notebook 14."""),
code("""import sys, os, warnings, time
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
from battery_loader.twin import fit_twin, cell_cycles
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))   # override only for dry runs
OUT_DIR = Path(os.environ.get("REAL_OUT", repo_root / "outputs")) / "m6_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 8))
import json
_cfg = Path(os.environ.get("REAL_OUT", repo_root / "outputs")) / "m3_v2" / "twin_config.json"
TWIN_KW = json.loads(_cfg.read_text())["twin_kw"] if _cfg.is_file() else dict(hysteresis=False)   # chosen on validation in Notebook 14
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
test_cells = [c for c in b.manifest["splits"].get("test", []) if c in timed and c in set(b.streams.cell)
              and c.split("/")[0] in ("HUST", "XJTU", "Farasis")]
GAPS_S = [60, 300, 900, 1800]
print(f"✓ {len(test_cells)} timed test cells")"""),
code("""rows, example = [], None
t0 = time.time()
for cell in test_cells:
    cyc = cell_cycles(b.streams, cell); ks = sorted(cyc)
    dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks]); typ = np.median(dur)
    regular = [k for k, d in zip(ks, dur) if 0.5 * typ <= d <= 1.5 * typ]
    evals = [k for k in regular[2:]]
    evals = [evals[j] for j in np.unique(np.linspace(0, len(evals) - 1, min(MAX_EVAL, len(evals))).round().astype(int))] if evals else []
    for k in evals:
        prev = [p for p in regular if p < k][-2:]
        if len(prev) < 2:
            continue
        tw = fit_twin([cyc[p][:3] for p in prev], **TWIN_KW)
        t, v, i, _ = cyc[k]
        g0 = int(0.4 * len(t))
        for gap in GAPS_S:
            g1 = int(np.searchsorted(t, t[g0] + gap))
            if g1 >= len(t) - 2 or g1 - g0 < 3 or (t[g1] - t[g0]) > 0.5 * (t[-1] - t[0]):
                continue
            m = np.zeros(len(t), bool); m[g0:g1] = True
            interp = np.interp(t[m], t[~m], v[~m])
            hold = np.full(m.sum(), v[g0 - 1])
            pred = v - tw.residual_mV(t, v, i, align_rows=slice(0, g0)) / 1000.0      # aligned twin prediction
            causal = pred[m] + (v[g0 - 1] - pred[g0 - 1])                               # continue from the last good sample
            e0, e1 = v[g0 - 1] - pred[g0 - 1], v[g1] - pred[g1]
            w = (t[m] - t[g0 - 1]) / (t[g1] - t[g0 - 1])
            bridged = pred[m] + (1 - w) * e0 + w * e1
            truth = v[m]
            rec = {"cell": cell, "dataset": cell.split("/")[0], "cycle": k, "gap_s": gap,
                   "i_range_A": float(np.ptp(i[m]))}
            for name, est in (("interpolation", interp), ("hold_last", hold), ("twin_causal", causal), ("twin_bridged", bridged)):
                rec[name] = float(np.sqrt(np.mean((est - truth) ** 2)) * 1000.0)
            rows.append(rec)
            if example is None and gap == 900:
                example = (cell, t, v, m, interp, causal, bridged)
res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "m6_v2_gap_rmse.csv", index=False)
METHODS = ["interpolation", "hold_last", "twin_causal", "twin_bridged"]
summary = res.groupby(["dataset", "gap_s"])[METHODS].median().round(1)
wins = res.groupby(["dataset", "gap_s"]).apply(lambda g: (g.twin_bridged < g.interpolation).mean()).round(3).rename("bridged_beats_interp")
print(f"{len(res)} gaps repaired ({time.time() - t0:.0f} s). Median RMSE over the gap (mV):")
print(summary.join(wins).to_string())
dyn = res[res.i_range_A > res.i_range_A.median()]
print("\\nGaps with changing load (current range above median):")
print(dyn.groupby("gap_s")[METHODS].median().round(1).to_string())"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ds, g in res.groupby("dataset"):
    med = g.groupby("gap_s")[METHODS].median()
    for mth, st in zip(["interpolation", "twin_bridged", "twin_causal"], ["o--", "s-", "^:"]):
        axes[0].plot(med.index / 60, med[mth], st, label=f"{ds} {mth}")
axes[0].set_xlabel("gap length (min)"); axes[0].set_ylabel("median RMSE over gap (mV)"); axes[0].set_yscale("log")
axes[0].legend(fontsize=7, ncol=2); axes[0].grid(alpha=0.3); axes[0].set_title("Repair error vs gap length (test cells)")
if example is not None:
    cell, t, v, m, interp, causal, bridged = example
    mm = (t - t[0]) / 60
    axes[1].plot(mm, v, "k", lw=1, label="true voltage")
    axes[1].plot(mm[m], interp, "--", label="interpolation"); axes[1].plot(mm[m], bridged, label="twin, bridged")
    axes[1].plot(mm[m], causal, ":", label="twin, causal"); axes[1].axvspan(mm[m][0], mm[m][-1], color="mistyrose", alpha=0.5)
    axes[1].set_title(f"{cell}: 15-min gap"); axes[1].set_xlabel("min"); axes[1].set_ylabel("V"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "m6_v2_repair.png", dpi=150); plt.close()
(OUT_DIR / "m6_v2_report.md").write_text("\\n".join([
    "# M6 v2: voltage reconstruction on real test cells", "",
    "Median RMSE over the gap (mV); `bridged_beats_interp` = share of gaps where the bridged twin beats interpolation.",
    "```", summary.join(wins).to_string(), "```", "", "Gaps with changing load:", "```",
    dyn.groupby("gap_s")[METHODS].median().round(1).to_string(), "```"]))
print("✓ Report:", OUT_DIR / "m6_v2_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "16_m6_real_repair.ipynb")
print("wrote notebooks/16_m6_real_repair.ipynb")
