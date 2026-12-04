"""Paper figures redrawn from the saved outputs with plain labels.

Writes outputs/paper_figures/{ekf_tradeoff,soh_results,long_drift,onset_free,diagnosis,soh_gate}.png;
paper/export_figures.py copies them into paper/figures.

    .venv/bin/python tools/paper_plots.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs"
OUT = OUT_ROOT / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "figure.dpi": 200})

FAMILY = {"voltage_bias_mV": "voltage bias", "voltage_drift_mV": "voltage drift", "current_gain_pct": "current gain",
          "current_offset_pct": "current offset", "coordinated_pct": "coordinated", "voltage_freeze": "voltage freeze",
          "replay": "replay", "replay_v": "replay (V)"}
STRAT = {"naive": "naive refit", "gated": "gated refit", "recover": "gated refit with recovery", "anchor": "anchor twin"}
PICKS = {"default (Draft 11)": ("default", "s"), "best SoC (val)": ("best SoC", "D"),
         "best SoC under sensor error (val)": ("best SoC with sensor error", "^"), "best detection (val)": ("best detection", "v")}


def ekf_tradeoff():
    s = pd.read_csv(OUT_ROOT / "m3_ekf_sweep/ekf_sweep_test_summary.csv")
    picked = json.loads((OUT_ROOT / "m3_ekf_sweep/ekf_sweep_config.json").read_text())["picked_on_validation"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, ds in zip(axes[:2], ("HUST", "XJTU")):
        g = s[(s.dataset == ds) & s.setting.str.startswith("q")]
        sc = ax.scatter(g.soc_rmse, g.auc_all, c=np.log10(g.gain), cmap="viridis", s=18)
        for key, (lab, mk) in PICKS.items():
            r = g[g.setting == picked[key]]
            ax.scatter(r.soc_rmse, r.auc_all, s=70, marker=mk, facecolor="none", edgecolor="k", label=lab)
        for name, ls, lab in (("twin", "--", "open-loop twin"), ("soc_check", ":", "SoC check")):
            ax.axhline(float(s[(s.dataset == ds) & (s.setting == name)].auc_all.iloc[0]), color="k", ls=ls, lw=1, label=lab)
        ax.set_xscale("log"); ax.set_xlabel("EKF SoC error on clean cycles, RMSE (% of charge range)")
        ax.set_ylabel("mean detection AUC (onset-free)"); ax.set_title(ds); ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=axes[1], label="log10 median filter gain")
    axes[0].legend(loc="lower right", fontsize=7)
    ax = axes[2]
    g = s[(s.dataset == "HUST") & s.setting.str.startswith("q")]
    ax.scatter(g.auc_voltage, g.auc_current, c=np.log10(g.gain), cmap="viridis", s=18, label="EKF settings")
    t = s[(s.dataset == "HUST") & (s.setting == "twin")]
    ax.scatter(t.auc_voltage, t.auc_current, marker="*", s=160, color="C3", label="open-loop twin")
    ax.plot([0.4, 1], [0.4, 1], color="0.7", lw=1)
    ax.set_xlabel("mean AUC, voltage bias and drift"); ax.set_ylabel("mean AUC, current, offset and coordinated")
    ax.set_title("HUST: the gain decides which channel the EKF trusts"); ax.legend(loc="lower left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "ekf_tradeoff.png"); plt.close(fig)


def soh_results():
    p = pd.read_parquet(OUT_ROOT / "m2_v2/m2_v2_test_predictions.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ds, g in p.groupby("dataset"):
        axes[0].scatter(g.soh, g.soh_pred, s=2, alpha=0.3, label=ds)
    lim = [p.soh.min() - 2, 105]
    axes[0].plot(lim, lim, "k--", lw=1)
    rmse = float(np.sqrt(np.mean((p.soh - p.soh_pred) ** 2)))
    r2 = 1 - float(np.sum((p.soh - p.soh_pred) ** 2) / np.sum((p.soh - p.soh.mean()) ** 2))
    axes[0].set_title(f"Held-out test cells: RMSE {rmse:.2f} %, R$^2$ {r2:.3f}")
    axes[0].set_xlabel("true SoH (%)"); axes[0].set_ylabel("estimated SoH (%)"); axes[0].legend(markerscale=4); axes[0].grid(alpha=0.3)
    for k, (ds, g) in enumerate(p.groupby("dataset")):
        cell = g.groupby("cell").size().idxmax()
        h = g[g.cell == cell].sort_values("cycle")
        axes[1].plot(h.cycle, h.soh, color=f"C{k}", lw=1.2, label=f"{ds} test cell, true")
        axes[1].scatter(h.cycle, h.soh_pred, color=f"C{k}", s=2, alpha=0.4)
    axes[1].set_title("One test cell per dataset: true (line), estimated (dots)")
    axes[1].set_xlabel("cycle"); axes[1].set_ylabel("SoH (%)"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "soh_results.png"); plt.close(fig)


def long_drift():
    d = pd.read_parquet(OUT_ROOT / "m3_long/long_drift_test_scores.parquet")
    thr = json.loads((OUT_ROOT / "m3_long/long_config.json").read_text())["thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, grp in zip(axes, ("HUST", "XJTU")):
        for k, (s, lab) in enumerate(STRAT.items()):
            for rate, ls in ((3.0, "-"), (0.0, ":")):
                g = d[(d.group == grp) & (d.rate == rate) & d.since_start.between(-2, 25)]
                y = (g[s] > thr[f"{grp}/{s}"]).groupby(g.since_start).mean()
                ax.plot(y.index, y.values, ls, color=f"C{k}", marker="o" if ls == "-" else None, ms=3,
                        label=lab if rate else None)
        ax.axvline(0, color="0.5", lw=1)
        ax.set_title(grp); ax.set_xlabel("cycles since the drift started (3 mV per cycle)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of runs alarmed (dotted: clean runs)"); axes[0].legend()
    fig.tight_layout(); fig.savefig(OUT / "long_drift.png"); plt.close(fig)


def onset_free():
    a = pd.read_csv(OUT_ROOT / "m5_m6_onset_free/ocv_consistent_fused.csv")
    r = pd.read_csv(OUT_ROOT / "m5_m6_onset_free/m6_onset_free_overall.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, (ds, g) in enumerate(a.groupby("dataset")):
        g = g.sort_values("gain_pct")
        axes[0].plot(g.gain_pct, g.auc_fused, "-o", color=f"C{k}", ms=4, label=f"{ds}: fused AUC")
        axes[0].plot(g.gain_pct, g.rate_fused, "--s", color=f"C{k}", ms=4, label=f"{ds}: share flagged")
    axes[0].set_xscale("log"); axes[0].set_ylim(0, 1.02); axes[0].set_xlabel("OCV-consistent current gain (%)")
    axes[0].set_title("OCV-consistent attacker against the fused detector"); axes[0].legend(); axes[0].grid(alpha=0.3)
    order = ["voltage_bias_mV", "voltage_drift_mV", "voltage_freeze", "replay_v"]
    r = r.set_index("attack").loc[order]
    x = np.arange(len(order)); w = 0.27
    for k, (col, lab) in enumerate((("received", "received voltage"), ("predict", "twin prediction"),
                                    ("chosen_by_M5", "repair chosen by the diagnosis"))):
        axes[1].bar(x + (k - 1) * w, r[col], w, label=lab)
    axes[1].set_xticks(x, [FAMILY[a] for a in order]); axes[1].set_yscale("log")
    axes[1].set_ylabel("median RMSE over the attacked span (mV)"); axes[1].set_title("Onset-free repair of alarmed voltage attacks")
    axes[1].legend(); axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(OUT / "onset_free.png"); plt.close(fig)


def _heat(ax, m, rows, cols, title):
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j] >= 0.005:
                ax.text(j, i, f"{100 * m[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="w" if m[i, j] > 0.6 else "k")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right"); ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)


def diagnosis():
    names = {"SENSOR_VOLTAGE": "voltage sensor", "SENSOR_CURRENT": "current sensor", "COORDINATED": "coordinated",
             "CAN_BUS_COMM": "bus (freeze)"}
    d = pd.read_parquet(OUT_ROOT / "m4_m5_v2/m4_m5_v2_test.parquet")
    d = d[d.alarm.astype(bool) & d.origin.astype(str).isin(names)]
    labs = list(names)
    m = pd.crosstab(d.origin.astype(str), d.org_pred.astype(str), normalize="index").reindex(index=labs, columns=labs, fill_value=0.0)
    c = pd.read_csv(OUT_ROOT / "m5_m6_onset_free/m5_onset_free_confusion.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    _heat(axes[0], m.to_numpy(), [names[x] for x in labs], [names[x] for x in labs],
          "Known onset, stored cycles: subsystem (% of row)")
    _heat(axes[1], c.to_numpy(), [FAMILY[x] for x in c.index], [FAMILY[x] for x in c.columns],
          "Onset-free, consecutive cycles: family (% of row)")
    fig.tight_layout(); fig.savefig(OUT / "diagnosis.png"); plt.close(fig)


def soh_gate():
    d = pd.read_parquet(OUT_ROOT / "m2_gate_fused/soh_gate_fused_scores.parquet").dropna(subset=["soh_shift"])
    d = d[d.attack != "clean"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, ds in zip(axes, ("HUST", "XJTU")):
        g = d[d.dataset == ds]
        for k, (fam, h) in enumerate(g.groupby("attack")):
            rel = h[~h.alarm.astype(bool)]
            ax.scatter(np.full(len(h), k) + np.random.default_rng(k).uniform(-0.3, 0.3, len(h)), h.soh_shift.abs(),
                       s=3, alpha=0.25, color="0.6")
            ax.scatter(np.full(len(rel), k) + np.random.default_rng(k + 9).uniform(-0.3, 0.3, len(rel)), rel.soh_shift.abs(),
                       s=4, alpha=0.6, color="C3")
        ax.axhline(1.0, color="k", ls=":", lw=1)
        fams = sorted(g.attack.unique())
        ax.set_xticks(range(len(fams)), [FAMILY[f] for f in fams], rotation=30, ha="right")
        ax.set_yscale("symlog", linthresh=0.1); ax.set_title(f"{ds} test cells, consecutive cycles"); ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("|SoH shift| (percentage points)")
    axes[0].scatter([], [], color="0.6", s=8, label="withheld (fused alarm)")
    axes[0].scatter([], [], color="C3", s=8, label="released")
    axes[0].plot([], [], "k:", label="1 pp")
    axes[0].legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "soh_gate.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (ekf_tradeoff, soh_results, long_drift, onset_free, diagnosis, soh_gate):
        f()
        print("wrote", f.__name__)
