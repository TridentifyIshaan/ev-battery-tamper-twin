"""Figures for Research Paper Draft 2, drawn from the saved notebook outputs.

    .venv/bin/python scratch/paper_figures.py      # writes scratch/paper_assets/*.png
"""
import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scratch" / "paper_assets"

FAMILIES = [
    ("voltage_bias_mV", "Voltage bias (mV)"),
    ("voltage_drift_mV", "Voltage drift (mV)"),
    ("current_gain_pct", "Current gain error (%)"),
    ("current_offset_pct", "Current offset (% of peak)"),
    ("coordinated_pct", "Coordinated V + I (%)"),
]
DETECTORS = [
    ("twin_auc", "Open-loop twin (proposed)", "#1f4e9c", "o", "-"),
    ("ekf_auc", "EKF χ² (same twin)", "#d9822b", "v", "--"),
    ("arx_auc", "ARX predictor", "#4a9a5b", "s", ":"),
    ("limits_auc", "Voltage limits", "#b23a3a", "^", "-."),
]


def auc_figure():
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/m3_v2/m3_v2_test_detection.csv"))
            if r["twin_auc"]]
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 1.95), sharey=True)
    for ax, (fam, title) in zip(axes, FAMILIES):
        for col, label, color, marker, ls in DETECTORS:
            for ds, alpha, lw in (("HUST", 1.0, 1.4), ("XJTU", 0.45, 0.9)):
                pts = sorted((float(r["magnitude"]), float(r[col])) for r in rows
                             if r["attack"] == fam and r["dataset"] == ds)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls if ds == "HUST" else ":",
                        color=color, marker=marker, ms=3, lw=lw, alpha=alpha,
                        label=label if (ds == "HUST" and fam == FAMILIES[0][0]) else None)
        ax.axhline(0.5, color="0.5", lw=0.6)
        ax.set_xscale("log")
        mags = sorted({float(r["magnitude"]) for r in rows if r["attack"] == fam})
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(mags)
        ax.set_xticklabels(["" if m == 15 else f"{m:g}" for m in mags])
        ax.set_title(title, fontsize=7.5)
        ax.set_ylim(0.35, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("AUC (test cells)")
    axes[0].plot([], [], "-", color="0.2", lw=1.4, label="HUST (solid)")
    axes[0].plot([], [], ":", color="0.2", lw=0.9, alpha=0.5, label="XJTU (faded)")
    fig.legend(loc="lower center", ncol=6, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.4)
    fig.savefig(OUT / "fig_auc.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    auc_figure()
    print("figures written to", OUT)
