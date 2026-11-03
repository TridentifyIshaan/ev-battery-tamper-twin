"""Generate notebooks/24_ekf_absorbs_current_error.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Why the EKF Absorbs a Current Gain Error and the Open-Loop Twin Does Not

**Proposition (linearised).** Let the measured current be $(1+\\varepsilon)I$ with a constant gain error $\\varepsilon$, let the OCV be locally linear with slope $H$, and let the EKF state be the charge offset $x$ with random-walk process noise. Over a stretch of constant current $I$ the true offset between the Coulomb count and the cell's charge grows by $a = -\\varepsilon I \\Delta t$ per sample. In steady state the EKF estimate lags this ramp by a constant, and its innovation converges to the constant mean $a/K$, where $K$ is the steady-state gain. The open-loop twin, by contrast, keeps the error in its charge axis, and its residual $r_k \\approx -H\\varepsilon q_k - R_0\\varepsilon I$ grows with the accumulated charge $q_k$.

*Proof sketch.* With error $e_k = x_k - \\hat x_k$, prediction gives $e_k^- = e_{k-1} + a$ and the update gives $e_k = (1 - KH)e_k^-$. The fixed point is $e^- = a/(KH)$, so the innovation $\\nu = He^- + $ noise has mean $a/K$, independent of $k$. For the open loop, $\\hat V_k = \\mathrm{OCV}((1+\\varepsilon)q_k) + R_0(1+\\varepsilon)I$, so $V_k - \\hat V_k = -H\\varepsilon q_k - R_0\\varepsilon I$ to first order.

This notebook checks both statements on HUST test cycles with a 5 % current gain error from the first sample: the EKF state should follow the drift $-\\varepsilon q$ (absorbed share near 1), its innovation should depart little from its clean level, and the twin residual should depart in proportion to $H\\varepsilon q$, so most strongly where the charge is high and the OCV curve is steep. The cycles charge and then discharge, so $q$ rises and falls within a cycle; peak departures over the whole cycle are compared."""),
code("""import sys, os, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore")

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.detect import blind_cases, ekf_trace
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m3_theory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
EPS = 0.05
b = load_bundle(BUNDLE)
test = [c for c in b.manifest["splits"]["test"] if c.startswith("HUST/")]
print(len(test), "HUST test cells")"""),
md("## 1. Every evaluated HUST test cycle"),
code("""rows, example = [], None
for cell in test:
    for base, hist, tw, (t, v, i), cases in blind_cases(b.streams[b.streams.cell == cell], cell,
                                                        attacks={"current_gain_pct": (100 * EPS,)}, modes=("start",),
                                                        twin_kw=TWIN_KW, max_eval_cycles=15):
        (_, _, _, _, v0, i0), (_, _, _, _, va, ia) = cases
        clean, att = ekf_trace(tw, t, v0, i0), ekf_trace(tw, t, va, ia)
        r_clean, r_att = tw.residual_mV(t, v0, i0), tw.residual_mV(t, va, ia)
        ic = -tw.dis_sign * i0
        q = np.cumsum(ic * np.clip(np.diff(t, prepend=t[0]), 0, None)) / 3600.0
        dr = r_att - r_clean                                 # departure of the twin residual (mV)
        dnu = 1000 * (att["nu"] - clean["nu"])                # departure of the EKF innovation (mV)
        dx = att["x"] - clean["x"]                            # extra charge offset absorbed by the EKF (Ah)
        big = np.abs(EPS * q) > 1e-3                        # where the drift exceeds 1 mAh
        rows.append({"cell": cell, "cycle": base["cycle"],
                     "twin_peak_mV": float(np.percentile(np.abs(dr), 95)),
                     "ekf_peak_mV": float(np.percentile(np.abs(dnu), 95)),
                     "absorbed_share": float(np.nanmedian(dx[big] / (-EPS * q[big]))) if big.any() else np.nan})
        if example is None and len(t) > 300:
            example = (cell, base["cycle"], t, q, dr, dnu, dx, clean, att)
res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "theory_check.csv", index=False)
res["peak_ratio"] = res.twin_peak_mV / res.ekf_peak_mV
summary = res[["twin_peak_mV", "ekf_peak_mV", "peak_ratio", "absorbed_share"]].describe().loc[["25%", "50%", "75%"]]
print(f"{len(res)} cycles of {res.cell.nunique()} cells; quartiles over cycles:")
print(summary.round(3).to_string())"""),
md("## 2. Figure: the same attacked cycle seen by the EKF and by the twin"),
code("""cell, cyc, t, q, dr, dnu, dx, clean, att = example
mins = (t - t[0]) / 60
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(mins, dr, color="C0", label="twin residual, attacked minus clean")
axes[0].plot(mins, dnu, color="C3", label="EKF innovation, attacked minus clean")
axes[0].set_ylabel("mV"); axes[0].set_title("(a) departure caused by a 5 % current gain error")
axes[1].plot(mins, 1000 * dx, color="C3", label="EKF charge-offset estimate, attacked minus clean")
axes[1].plot(mins, -1000 * EPS * q, "k--", label="drift of the Coulomb count, $-\\\\varepsilon q$")
axes[1].set_ylabel("mAh"); axes[1].set_title("(b) the EKF state absorbs the drift")
axes[2].plot(1000 * q, dr, ".", ms=2, color="C0")
axes[2].set_xlabel("accumulated charge q (mAh)"); axes[2].set_ylabel("mV")
axes[2].set_title("(c) twin departure grows with charge")
for ax in axes[:2]:
    ax.set_xlabel("time in cycle (min)"); ax.legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.3)
plt.suptitle(f"{cell}, cycle {cyc}", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "ekf_vs_twin.png", dpi=150); plt.close()
display(Image(OUT_DIR / "ekf_vs_twin.png"))
(OUT_DIR / "theory_report.md").write_text("\\n".join([
    "# EKF innovation against open-loop twin residual (Notebook 24)", "",
    f"HUST test cycles, {100 * EPS:g} % current gain error from the first sample. Peaks are 95th percentiles of the",
    "absolute departure (attacked minus clean) over the cycle; absorbed_share is the EKF's extra charge offset",
    "divided by the Coulomb-count drift -eps*q, where that drift exceeds 1 mAh. Quartiles over cycles.", "",
    "```", summary.round(3).to_string(), "```", "",
    f"Example figure: {cell}, cycle {cyc}."]))
print("✓ report:", OUT_DIR / "theory_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "24_ekf_absorbs_current_error.ipynb")
print("wrote notebooks/24_ekf_absorbs_current_error.ipynb")
