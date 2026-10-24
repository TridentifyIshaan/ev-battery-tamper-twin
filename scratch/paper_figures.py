"""Figures for Research Paper Draft 2, drawn from the saved notebook outputs and the
real-data bundle (outputs/real_bundle).

    .venv/bin/python scratch/paper_figures.py      # writes scratch/paper_assets/*.png
"""
import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scratch" / "paper_assets"
BUNDLE = ROOT / "outputs" / "real_bundle"

for f in ("/System/Library/Fonts/Supplemental/Charter.ttc",):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Charter", "DejaVu Serif"], "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
DS_COLOR = {"Stanford": "#2f6db3", "HUST": "#d9822b", "XJTU": "#3d9a5b", "Farasis": "#b23a3a"}
DET = [("twin_auc", "Open-loop twin (proposed)", "#1f4e9c", "o"),
       ("ekf_auc", "EKF χ² (same twin)", "#d9822b", "v"),
       ("arx_auc", "ARX predictor", "#4a9a5b", "s"),
       ("limits_auc", "Voltage limits", "#b23a3a", "^")]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_qv():
    cyc = pd.read_parquet(BUNDLE / "cycles.parquet", columns=["cell", "cycle", "capacity", "complete"])
    z = np.load(BUNDLE / "curves.npz")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, cell, grid in ((axes[0], "HUST/10-4", "v_grid_lfp"), (axes[1], "XJTU/3C_battery-3", "v_grid_nmc")):
        idx = np.flatnonzero((cyc["cell"] == cell).to_numpy() & cyc["complete"].to_numpy())
        cap = cyc["capacity"].to_numpy()[idx]
        ref = np.median(cap[1:11])
        soh = 100 * cap / ref
        v = z[grid]
        sel = idx[np.linspace(0, len(idx) - 1, 14).astype(int)]
        norm = matplotlib.colors.Normalize(soh.min(), min(soh.max(), 102))
        for k in sel:
            q = z["dis"][k]
            ok = np.isfinite(q)
            ax.plot(q[ok], v[ok], color=plt.cm.viridis(norm(100 * cyc["capacity"].iat[k] / ref)), lw=1.1)
        sm = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
        fig.colorbar(sm, ax=ax, pad=0.02).set_label("SoH (%)")
        ax.set_xlabel("Discharged charge Q (Ah)")
        ax.set_ylabel("Voltage (V)")
        ax.set_title(f"{cell.split('/')[0]} test cell ({'LFP' if 'lfp' in grid else 'NMC'})")
    fig.tight_layout()
    save(fig, "fig_qv.png")


def fig_soh():
    p = pd.read_parquet(ROOT / "outputs/m2_v2/m2_v2_test_predictions.parquet")
    fig = plt.figure(figsize=(7.2, 3.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    for ds, c in DS_COLOR.items():
        d = p[p.dataset == ds]
        ax.scatter(d.soh, d.soh_pred, s=2, alpha=0.25, color=c, label=ds, rasterized=True)
    lim = (55, 107)
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("True SoH (%)")
    ax.set_ylabel("Estimated SoH (%)")
    ax.set_title("(a) All 43 test cells, 47,057 cycles")
    ax.legend(markerscale=5, loc="upper left", frameon=False)
    cells = {"Stanford": "Stanford/FastCharge_000001_CH30_structure", "HUST": "HUST/10-4",
             "XJTU": "XJTU/3C_battery-3", "Farasis": None}
    for n, (ds, cell) in enumerate(cells.items()):
        a = fig.add_subplot(gs[n // 2, 1 + n % 2])
        d = p[p.dataset == ds]
        if cell is None:
            cell = d.groupby("cell").size().idxmax()
        d = d[d.cell == cell].sort_values("cycle")
        if ds == "Farasis":
            a.scatter(d.cycle, d.soh, s=1.5, color="0.2", label="true", rasterized=True)
        else:
            a.plot(d.cycle, d.soh, color="0.2", lw=1.0, label="true")
        a.scatter(d.cycle, d.soh_pred, s=2, color=DS_COLOR[ds], alpha=0.6, label="estimated", rasterized=True)
        a.set_title(f"({'bcde'[n]}) {ds}", fontsize=8.5)
        a.tick_params(labelsize=7)
        if n >= 2:
            a.set_xlabel("Cycle")
        if n % 2 == 0:
            a.set_ylabel("SoH (%)")
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    save(fig, "fig_soh.png")


def fig_soh_bars():
    m = pd.read_csv(ROOT / "outputs/m2_v2/m2_v2_test_metrics.csv").set_index("dataset").loc[
        ["Stanford", "HUST", "XJTU", "Farasis"]]
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ax.bar(x - 0.27, m.ICA_baseline_rmse, 0.27, color="#c9c9c9", label="ICA baseline")
    ax.bar(x, m.CNN_rmse, 0.27, color="#e3a869", label="1D CNN")
    ax.bar(x + 0.27, m.rmse, 0.27, color="#1f4e9c", label="Selected model")
    for xi, v in zip(x, m.rmse):
        ax.text(xi + 0.27, v + 0.12, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, m.index)
    ax.set_ylabel("Test RMSE (% SoH)")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_soh_bars.png")


def fig_auc():
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/m3_v2/m3_v2_test_detection.csv")) if r["twin_auc"]]
    fams = [("voltage_bias_mV", "(a) Voltage bias (mV)"), ("voltage_drift_mV", "(b) Voltage drift (mV)"),
            ("current_gain_pct", "(c) Current gain error (%)"), ("current_offset_pct", "(d) Current offset (% of peak)"),
            ("coordinated_pct", "(e) Coordinated V + I (%)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, (fam, title) in zip(axes.flat, fams):
        mags = sorted({float(r["magnitude"]) for r in rows if r["attack"] == fam})
        for col, label, color, marker in DET:
            for ds, ls, alpha in (("HUST", "-", 1.0), ("XJTU", "--", 0.45)):
                pts = sorted((float(r["magnitude"]), float(r[col])) for r in rows
                             if r["attack"] == fam and r["dataset"] == ds)
                ax.plot([q[0] for q in pts], [q[1] for q in pts], ls, color=color, marker=marker, ms=3.5,
                        lw=1.4 if ds == "HUST" else 1.0, alpha=alpha)
        ax.axhline(0.5, color="0.4", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(mags, ["" if m == 15 else f"{m:g}" for m in mags])
        ax.set_ylim(0.38, 1.03)
        ax.set_title(title)
        ax.set_ylabel("AUC")
    ax = axes.flat[5]
    fr = [r for r in rows if r["attack"] == "voltage_freeze"]
    x = np.arange(len(DET))
    for j, (ds, alpha) in enumerate((("HUST", 1.0), ("XJTU", 0.45))):
        r = next(r for r in fr if r["dataset"] == ds)
        ax.bar(x + (j - 0.5) * 0.38, [float(r[c]) for c, *_ in DET], 0.38, color=[d[2] for d in DET],
               alpha=alpha, label=ds)
    ax.set_xticks(x, ["Twin", "EKF", "ARX", "Limits"])
    ax.axhline(0.5, color="0.4", lw=0.7, ls=":")
    ax.set_ylim(0, 1.05)
    ax.set_title("(f) Voltage freeze")
    ax.set_ylabel("AUC")
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.4, label=lab) for _, lab, c, m in DET]
    handles += [plt.Line2D([], [], color="0.2", ls="-", label="HUST (solid / full bar)"),
                plt.Line2D([], [], color="0.2", ls="--", alpha=0.5, label="XJTU (dashed / faded bar)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.0)
    save(fig, "fig_auc.png")


def fig_multicycle():
    d = pd.read_csv(ROOT / "outputs/m3_v2/m3_v2_multicycle.csv")
    d = d[d.dataset == "HUST"]
    cases = [("clean", 0.0, "Clean"), ("voltage_bias_mV", 25.0, "V bias\n25 mV"),
             ("voltage_drift_mV", 50.0, "V drift\n50 mV"), ("current_gain_pct", 5.0, "I gain\n5%"),
             ("current_offset_pct", 2.0, "I offset\n2%"), ("coordinated_pct", 5.0, "Coord.\n5%")]
    x = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    for j, (n, c) in enumerate(((1, "#c6d4ea"), (3, "#7c9fd1"), (5, "#1f4e9c"))):
        vals = [100 * d[(d.attack == a) & (d.magnitude == m) & (d.N == n)].rate.iat[0] for a, m, _ in cases]
        ax.bar(x + (j - 1) * 0.27, vals, 0.27, color=c, label=f"N = {n} cycles")
    ax.set_xticks(x, [c[2] for c in cases], fontsize=7.5)
    ax.set_ylabel("Runs flagged (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_multicycle.png")


def fig_diagnosis():
    imp = [("Residual shift (mV)", 0.2379), ("Residual slope (mV/min)", 0.0520), ("Residual shift (z)", 0.0482),
           ("Residual–current corr.", 0.0388), ("Residual std. ratio", 0.0382), ("Twin score", 0.0368),
           ("ARX score", 0.0134), ("Residual–charge corr.", 0.0127), ("Twin fit RMSE", 0.0116),
           ("Voltage std. ratio", 0.0056), ("Limit score", 0.0007)]
    t = pd.read_parquet(ROOT / "outputs/m4_m5_v2/m4_m5_v2_test.parquet")
    a = t[t.alarm.astype(bool) & (t.origin != "NORMAL")]
    labels = ["SENSOR_VOLTAGE", "SENSOR_CURRENT", "COORDINATED", "CAN_BUS_COMM"]
    names = ["V sensor", "I sensor", "Coordinated", "Bus freeze"]
    cm = pd.crosstab(a.origin, a.org_pred).reindex(index=labels, columns=labels, fill_value=0).to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax1.barh([i[0] for i in imp][::-1], [i[1] for i in imp][::-1], color="#1f4e9c")
    ax1.set_xlabel("Drop in test AUC when permuted")
    ax1.set_title("(a) Permutation importance (provenance)")
    ax1.grid(axis="y", visible=False)
    rown = cm / cm.sum(1, keepdims=True)
    ax2.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                     color="white" if rown[i, j] > 0.6 else "black")
    ax2.set_xticks(range(4), names, rotation=25, ha="right")
    ax2.set_yticks(range(4), names)
    ax2.set_xlabel("Predicted subsystem")
    ax2.set_ylabel("True subsystem")
    ax2.set_title(f"(b) Subsystem on {cm.sum():,} flagged cycles")
    ax2.grid(False)
    fig.tight_layout()
    save(fig, "fig_diagnosis.png")


def _twin_cycle(cell, which=0.5):
    """Twin fitted on two previous regular cycles of ``cell`` and the evaluated cycle
    (same selection rule as the M3/M6 notebooks)."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from battery_loader.twin import cell_cycles, fit_twin
    streams = pd.read_parquet(BUNDLE / "streams.parquet", filters=[("cell", "==", cell)])
    cyc = cell_cycles(streams, cell)
    ks = sorted(cyc)
    dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks])
    typ = np.median(dur)
    regular = [k for k, d in zip(ks, dur) if 0.5 * typ <= d <= 1.5 * typ]
    k = regular[2:][int(which * (len(regular) - 3))]
    prev = [q for q in regular if q < k][-2:]
    tw = fit_twin([cyc[q][:3] for q in prev], hysteresis=False)
    return tw, cyc[k]


def fig_repair():
    cols = ["interpolation", "hold_last", "twin_causal", "twin_bridged"]
    g = pd.read_csv(ROOT / "outputs/m6_v2/m6_v2_gap_rmse.csv").groupby(["dataset", "gap_s"])[cols].median().reset_index()
    meth = [("interpolation", "Linear interpolation", "#b23a3a", "o", "--"),
            ("hold_last", "Hold last value", "#999999", "s", ":"),
            ("twin_causal", "Causal twin", "#4a9a5b", "^", "-."),
            ("twin_bridged", "Bridged twin", "#1f4e9c", "D", "-")]
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    for k, ds in enumerate(("HUST", "XJTU")):
        ax = fig.add_subplot(gs[0, k])
        d = g[g.dataset == ds]
        for col, lab, c, m, ls in meth:
            ax.plot(d.gap_s / 60, d[col].clip(lower=0.05), ls, color=c, marker=m, ms=3.5, label=lab)
        ax.set_yscale("log")
        ax.set_xticks([1, 5, 15, 30])
        ax.set_xlabel("Gap length (min)")
        ax.set_ylabel("Median RMSE over gap (mV)")
        ax.set_title(f"({'ab'[k]}) {ds} test cells")
        if k == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for k, cell in enumerate(("HUST/10-4", "XJTU/3C_battery-3")):
        tw, (t, v, i, _) = _twin_cycle(cell)
        g0 = int(0.4 * len(t))
        g1 = int(np.searchsorted(t, t[g0] + 1800 if k == 0 else t[g0] + 900))
        m = np.zeros(len(t), bool)
        m[g0:g1] = True
        interp = np.interp(t[m], t[~m], v[~m])
        pred = v - tw.residual_mV(t, v, i, align_rows=slice(0, g0)) / 1000.0
        e0, e1 = v[g0 - 1] - pred[g0 - 1], v[g1] - pred[g1]
        w = (t[m] - t[g0 - 1]) / (t[g1] - t[g0 - 1])
        bridged = pred[m] + (1 - w) * e0 + w * e1
        causal = pred[m] + e0
        mn = (t - t[0]) / 60
        ax = fig.add_subplot(gs[1, k])
        lo, hi = max(0, g0 - (g1 - g0)), min(len(t), g1 + (g1 - g0))
        ax.axvspan(mn[g0], mn[g1 - 1], color="#f6d9d9", lw=0)
        ax.plot(mn[lo:hi], v[lo:hi], color="0.15", lw=1.3, label="True voltage")
        ax.plot(mn[m], interp, "--", color="#b23a3a", lw=1.3, label="Interpolation")
        ax.plot(mn[m], causal, "-.", color="#4a9a5b", lw=1.2, label="Causal twin")
        ax.plot(mn[m], bridged, "-", color="#1f4e9c", lw=1.4, label="Bridged twin")
        ax.set_xlabel("Time in cycle (min)")
        ax.set_ylabel("Voltage (V)")
        gap_min = round((t[g1] - t[g0]) / 60)
        ax.set_title(f"({'cd'[k]}) {cell.split('/')[0]} test cell, {gap_min}-min gap (shaded)")
        if k == 0:
            ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_repair.png")


def fig_residual():
    sys_path = str(ROOT / "src")
    import sys
    sys.path.insert(0, sys_path)
    from battery_loader.detect import apply_attack
    tw, (t, v, i, _) = _twin_cycle("HUST/10-4")
    onset = int(0.3 * len(t))
    r0 = float(abs(tw.coef[-1 - len(tw.taus)]))
    mn = (t - t[0]) / 60
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axes[0].plot(mn, v, color="0.15", lw=1.1, label="Voltage")
    ax2 = axes[0].twinx()
    ax2.plot(mn, i, color="#d9822b", lw=0.9, alpha=0.8, label="Current")
    ax2.set_ylabel("Current (A)", color="#d9822b")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    axes[0].set_xlabel("Time in cycle (min)")
    axes[0].set_ylabel("Voltage (V)")
    axes[0].set_title("(a) HUST test cell: measured cycle", pad=16)
    cases = [("clean", 0, "Clean", "0.3"), ("voltage_bias_mV", 25, "+25 mV voltage bias", "#1f4e9c"),
             ("current_gain_pct", 5, "+5% current gain", "#b23a3a")]
    for fam, mag, lab, c in cases:
        vv, ii = (v, i) if fam == "clean" else apply_attack(v, i, fam, mag, onset, r0)
        r = tw.residual_mV(t, vv, ii, align_rows=slice(0, onset))
        sm = pd.Series(r).rolling(15, center=True, min_periods=1).median()
        axes[1].plot(mn, sm, color=c, lw=1.2 if fam != "clean" else 1.0, label=lab)
    axes[1].axvline(mn[onset], color="0.3", ls=":", lw=1)
    axes[1].text(mn[onset], axes[1].get_ylim()[1] * 0.95, " attack onset (30%)", va="top", fontsize=7.5)
    axes[1].set_xlabel("Time in cycle (min)")
    axes[1].set_ylabel("Twin residual (mV)")
    axes[1].set_title("(b) Open-loop twin residual", pad=16)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99),
                   handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "fig_residual.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_qv, fig_soh, fig_soh_bars, fig_auc, fig_multicycle, fig_diagnosis, fig_repair, fig_residual):
        f()
        print("wrote", f.__name__)
