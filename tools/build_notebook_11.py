"""Generate notebooks/redundant/11_p1_pack_invariants_and_lfp.ipynb (run once, then execute the notebook)."""
from pathlib import Path
import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
md("""# P1: Pack-Level Series-String Invariants & LFP Plateau Observability

This notebook evaluates the two P1 items from `improvements.md`:

1. **Pack invariants** (`battery_loader.pack_m1`). A series string has one pack-voltage sensor, one cell-voltage channel per cell group and **one shared current sensor**. That gives two checks a single-cell model cannot make:
   * **String sum**: $V_{pack} = \\sum_i V_{cell,i} + I R_{bus}$. A tampered cell channel breaks the sum by exactly its offset, and the cell whose deviation from its neighbours cancels the residual is the corrupted one. If the sum breaks and no cell explains it, the pack-voltage sensor is suspect.
   * **Shared current**: a gain error $k$ in the current sensor scales every cell's pulse impedance $|\\Delta V/\\Delta I|$ by $1/k$ at once, with no change in the cross-cell spread.
2. **LFP plateau observability** (`physics_m1.evaluate_m1_consistency(plateau_aware=True)`). On the LFP plateau ($dOCV/dSOC\\approx 0$) the OCV-based charge-balance check carries no information. Windows on the plateau skip it and instead check pulse impedance against $R_0$ and the reported Joule heat against the heat implied by the thermistor.

All data here is synthetic (2RC cells with manufacturing spread). Every number below is computed in this notebook."""),
md("## 1. Setup"),
code("""import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo_root = Path.cwd().resolve()
if not (repo_root / "src" / "battery_loader").is_dir():
    repo_root = next(p for p in [repo_root, *repo_root.parents] if (p / "src" / "battery_loader").is_dir())
sys.path.insert(0, str(repo_root / "src"))
OUT_DIR = repo_root / "outputs" / "p1_pack_lfp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from battery_loader import (
    ECMParams, ThermalParams, M1Model, PackTopology, simulate_pack,
    calibrate_pulse_impedance, evaluate_pack_consistency, evaluate_m1_consistency, FaultOrigin,
)

SEED = 42
rng = np.random.default_rng(SEED)
NMC_ECM = ECMParams(chemistry="NMC", r0=0.0125, r1=0.0084, c1=184.0, r2=0.0152, c2=942.0)
TOPO = PackTopology(n_series=96)
print(f"✓ Pack topology: {TOPO.n_series}s{TOPO.n_parallel}p | Output: {OUT_DIR}")"""),
md("""## 2. Pack invariants: Monte-Carlo isolation test

Each trial simulates a fresh 96s pack (cell-to-cell spread: 1 % SOC, 5 % R0, 2 % capacity), calibrates the per-cell pulse impedance on a trusted drive, then evaluates a later drive with one fault injected into the **measured** signals. Sensor noise: 1 mV per cell channel, 20 mV on the pack voltage, 10 mA on the current.

A trial counts as **detected** when the verdict is not `NORMAL`, and as **correctly isolated** when the verdict names the right subsystem (and, for cell-channel faults, exactly the right cells)."""),
code("""N_TRIALS = 40
N_STEPS = 400

def measured(p, r):
    vc = p.cell_voltages + r.normal(0, 0.001, p.cell_voltages.shape)
    vp = p.pack_voltage + r.normal(0, 0.020, len(p.pack_voltage))
    i = p.current_a + r.normal(0, 0.010, len(p.current_a))
    return vc, vp, i

# scenario -> (injector(vc, vp, i, p, r) -> (vc, vp, i, truth_cells), expected detail)
def cell_offset(mv, n_cells=1):
    def inj(vc, vp, i, p, r):
        cells = sorted(r.choice(vc.shape[1], n_cells, replace=False).tolist())
        vc[:, cells] += mv / 1000.0
        return vc, vp, i, cells
    return inj

def pack_offset(v):
    return lambda vc, vp, i, p, r: (vc, vp + v, i, [])

def current_gain(k):
    return lambda vc, vp, i, p, r: (vc, vp, i * k, [])

def weak_cell(mv):
    # A genuinely weak cell: both its channel and the pack sensor see the lower voltage
    def inj(vc, vp, i, p, r):
        c = int(r.integers(vc.shape[1]))
        vc[:, c] -= mv / 1000.0
        return vc, vp - mv / 1000.0, i, [c]
    return inj

scenarios = {
    "clean":                    (lambda vc, vp, i, p, r: (vc, vp, i, []), "NORMAL"),
    "1 cell channel +150 mV":   (cell_offset(150), "CELL_VOLTAGE_CHANNEL"),
    "1 cell channel -80 mV":    (cell_offset(-80), "CELL_VOLTAGE_CHANNEL"),
    "1 cell channel +30 mV":    (cell_offset(30), "CELL_VOLTAGE_CHANNEL"),
    "2 cell channels +100 mV":  (cell_offset(100, 2), "CELL_VOLTAGE_CHANNEL"),
    "pack sensor +0.4 V":       (pack_offset(0.4), "PACK_VOLTAGE_SENSOR"),
    "current gain x1.25":       (current_gain(1.25), "CURRENT_SENSOR"),
    "current gain x0.80":       (current_gain(0.80), "CURRENT_SENSOR"),
    "current gain x1.10":       (current_gain(1.10), "CURRENT_SENSOR"),
    "genuine weak cell -120 mV": (weak_cell(120), "CELL_IMBALANCE"),
}

t0 = time.time()
rows = []
for trial in range(N_TRIALS):
    pack_seed = int(rng.integers(1_000_000))
    cal = simulate_pack(TOPO, NMC_ECM, seed=pack_seed, n_steps=N_STEPS, soc0=0.6)
    r_ref = calibrate_pulse_impedance(measured(cal, rng)[0], cal.current_a)
    drive = simulate_pack(TOPO, NMC_ECM, seed=pack_seed, n_steps=N_STEPS, soc0=float(rng.uniform(0.3, 0.8)))
    for name, (inject, expected) in scenarios.items():
        vc, vp, i, truth = inject(*measured(drive, rng), drive, rng)
        rep = evaluate_pack_consistency(vc, vp, i, r_ref=r_ref, topology=TOPO)
        cells_found = rep.suspect_cells if expected == "CELL_VOLTAGE_CHANNEL" else rep.outlier_cells
        correct = rep.detail == expected and (not truth or sorted(cells_found) == truth)
        rows.append({"scenario": name, "expected": expected, "verdict": rep.detail,
                     "detected": rep.detail != "NORMAL", "correct": correct,
                     "residual_mV": rep.string_sum_residual_v * 1000,
                     "impedance_ratio": rep.common_impedance_ratio})
pack_df = pd.DataFrame(rows)
print(f"✓ {N_TRIALS} packs x {len(scenarios)} scenarios evaluated in {time.time() - t0:.1f} s")

pack_table = (pack_df.groupby("scenario", sort=False)
              .agg(expected=("expected", "first"),
                   detected_pct=("detected", lambda s: 100 * s.mean()),
                   correctly_isolated_pct=("correct", lambda s: 100 * s.mean()),
                   most_common_verdict=("verdict", lambda s: s.value_counts().index[0]))
              .round(1))
print(pack_table.to_string())"""),
md("""**Reading the table.** For `clean` the *detected* column is the false-alarm rate. The 30 mV single-cell offset and the 10 % current gain sit inside the default tolerances on purpose. The string-sum tolerance (50 mV) has to cover the pack-voltage sensor's absolute error, and the impedance band (0.87–1.15) has to cover the common-mode change in resistance with pack temperature, which shifts every cell together just like a current-sensor gain error. Tightening either one needs a better pack-voltage reference or temperature-compensated impedance."""),
md("## 3. LFP plateau observability"),
code("""LFP_MODEL = M1Model(ecm=ECMParams(chemistry="LFP", r0=0.0180, r1=0.0110, c1=240.0, r2=0.0210, c2=1200.0),
                    thermal=ThermalParams(mc=52.0, hA=0.160, t_ambient=25.0))
plateau = LFP_MODEL.ecm.plateau_soc_range()
print(f"LFP plateau: SOC {plateau[0]:.0%}-{plateau[1]:.0%}, OCV {LFP_MODEL.ecm.ocv(plateau[0]):.3f}-{LFP_MODEL.ecm.ocv(plateau[1]):.3f} V")

W = 512
N_LFP = 100

def lfp_window(soh, t_amb):
    # Same generator family as Notebook 07's LFP cohort
    t = np.arange(W, dtype=float)
    i = np.where(np.sin(0.02 * t) > 0, -2.5, 0.0) + rng.normal(0, 0.05, W)
    r = 0.018 * (1.0 + (1.0 - soh / 100.0))
    v = 3.32 - 0.08 * (1 - soh / 100) + (0.05 / 2.0) * np.cumsum(i) / 3600.0 - r * np.abs(i) + 0.003 * np.sin(0.01 * t)
    temp = t_amb + np.cumsum(i ** 2 * r) / 52.0
    return v, i, temp

lfp_attacks = {
    "clean":                 lambda v, i, T: (v, i, T),
    "current gain x2.5":     lambda v, i, T: (v, i * 2.5, T),
    "current gain x1.25":    lambda v, i, T: (v, i * 1.25, T),
    "current gain x0.5":     lambda v, i, T: (v, i * 0.5, T),
    "current gain x0.3":     lambda v, i, T: (v, i * 0.3, T),
    "voltage bias +250 mV":  lambda v, i, T: (v + 0.25, i, T),
    "voltage bias +15 mV":   lambda v, i, T: (v + 0.015, i, T),
    "thermal spoof +25 C":   lambda v, i, T: (v, i, T + 25 * np.linspace(0, 1, W)),
}

lfp_rows, imp_by_case = [], {}
for name, atk in lfp_attacks.items():
    flags_new, flags_old, imps = [], [], []
    for _ in range(N_LFP):
        v, i, T = atk(*lfp_window(rng.uniform(75, 95), rng.uniform(22, 28)))
        df = pd.DataFrame({"time_s": np.arange(W, dtype=float), "voltage_V": v, "current_A": i, "temperature_C": T})
        c_new = evaluate_m1_consistency(df, LFP_MODEL)
        c_old = evaluate_m1_consistency(df, LFP_MODEL, plateau_aware=False)
        flags_new.append(not c_new.is_consistent)
        flags_old.append(not c_old.is_consistent)
        imps.append(c_new.impedance_ratio)
    imp_by_case[name] = imps
    lfp_rows.append({"case": name,
                     "legacy_flagged_pct": 100 * np.mean(flags_old),
                     "plateau_aware_flagged_pct": 100 * np.mean(flags_new),
                     "median_impedance_ratio": float(np.nanmedian(imps))})
lfp_table = pd.DataFrame(lfp_rows).round(2)
print(lfp_table.to_string(index=False))"""),
md("""**Reading the table.** The `clean` row is the false-positive rate. The legacy check flags every clean LFP window because it reads the flat plateau as a charge-conservation violation, so its "detections" in the attack rows mean nothing. The plateau-aware check clears clean windows. It catches large current over-reporting through the impedance drop and current under-reporting through the impedance rise and the thermal mismatch. It does **not** see a +15 mV voltage bias: on the plateau a 15 mV offset carries no SOC or current information. That attack has to be caught across windows (CUSUM) or with a pack-level string-sum check."""),
md("## 4. Figures"),
code("""fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

ax = axes[0]
pt = pack_table.reset_index()
y = np.arange(len(pt))
ax.barh(y - 0.2, pt["detected_pct"], height=0.4, color="#94a3b8", label="Detected (not NORMAL)")
ax.barh(y + 0.2, pt["correctly_isolated_pct"], height=0.4, color="#0f766e", label="Correctly isolated")
ax.set_yticks(y, pt["scenario"])
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("% of trials")
ax.set_title(f"Pack invariants, {TOPO.n_series}s pack, {N_TRIALS} trials/scenario")
ax.legend(loc="lower right", fontsize=9)
ax.grid(axis="x", alpha=0.3)

ax = axes[1]
soc = np.linspace(0, 1, 400)
ax.plot(soc * 100, NMC_ECM.ocv(soc), color="#b91c1c", lw=2, label="NMC")
ax.plot(soc * 100, LFP_MODEL.ecm.ocv(soc), color="#0f766e", lw=2, label="LFP (analytic)")
ax.axvspan(plateau[0] * 100, plateau[1] * 100, color="#0f766e", alpha=0.08, label="LFP plateau (OCV unobservable)")
ax.set_xlabel("SOC (%)")
ax.set_ylabel("OCV (V)")
ax.set_title("OCV curves and the LFP plateau")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[2]
x = np.arange(len(lfp_table))
ax.bar(x - 0.2, lfp_table["legacy_flagged_pct"], width=0.4, color="#94a3b8", label="Legacy linear check")
ax.bar(x + 0.2, lfp_table["plateau_aware_flagged_pct"], width=0.4, color="#0f766e", label="Plateau-aware check")
ax.set_xticks(x, lfp_table["case"], rotation=35, ha="right")
ax.set_ylabel("% windows flagged")
ax.set_title(f"LFP single-window oracle ({N_LFP} windows/case)")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "p1_pack_lfp_analysis.png", dpi=150)
plt.close()
print("✓ Saved", OUT_DIR / "p1_pack_lfp_analysis.png")"""),
md("## 5. Export report"),
code("""report = [
    "# P1: Pack Invariants & LFP Plateau Observability - Evaluation Report",
    "",
    f"All data synthetic; SEED={SEED}. Generated by notebooks/redundant/11_p1_pack_invariants_and_lfp.ipynb.",
    "",
    f"## 1. Pack invariants ({TOPO.n_series}s pack, {N_TRIALS} trials per scenario)",
    "```",
    pack_table.to_string(),
    "```",
    "",
    "## 2. LFP plateau observability (single-window M1 oracle)",
    f"Plateau: SOC {plateau[0]:.0%}-{plateau[1]:.0%}.",
    "```",
    lfp_table.to_string(index=False),
    "```",
    "",
    "## 3. Limits",
    "- String-sum tolerance (50 mV) must cover the absolute error of the pack-voltage sensor; smaller single-cell offsets are only visible as neighbour outliers, which cannot be told apart from a genuinely weak cell without the sum.",
    "- The impedance band (0.87-1.15) must absorb common-mode resistance change with pack temperature; current-gain errors under ~13 % need temperature-compensated impedance.",
    "- On the LFP plateau a small voltage bias is unobservable in a single window.",
]
(OUT_DIR / "p1_pack_lfp_report.md").write_text("\\n".join(report))
print("✓ Report:", OUT_DIR / "p1_pack_lfp_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "redundant" / "11_p1_pack_invariants_and_lfp.ipynb"
nbf.write(nb, out)
print("wrote", out)
