"""Supplement figures S2, S4, S5, S8 and S11 redrawn with plain labels (no cell or column codes).

Same data and computation as Notebooks 18 (Q(V) curves), 24 (EKF against twin), 14 (residual
example), 17 (robustness) and 31 (Tier C drift); only titles, legends and tick labels change.
Writes outputs/paper_figures/{qv_curves,ekf_vs_twin,residual_example,robustness,tier_c_drift}.png;
paper/export_figures.py copies them into paper/figures.

    .venv/bin/python tools/paper_plots_extra.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.detect import blind_cases, ekf_trace  # noqa: E402
from battery_loader.twin import cell_cycles, fit_twin  # noqa: E402

OUT_ROOT = ROOT / "outputs"
OUT = OUT_ROOT / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "figure.dpi": 200})
TWIN_KW = json.loads((OUT_ROOT / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
FAMILY = {"voltage_bias_mV": ("voltage bias", "mV"), "voltage_drift_mV": ("voltage drift", "mV"),
          "current_gain_pct": ("current gain", "%"), "current_offset_pct": ("current offset", "%"),
          "coordinated_pct": ("coordinated", "%"), "voltage_freeze": ("voltage freeze", "")}
DS = {"RWTH": "RWTH", "SDU": "SDU", "SNL_LFP": "SNL LFP", "UL_Purdue": "UL-Purdue"}


def qv_curves(b):
    cyc = b.cycles[["cell", "cycle", "capacity", "complete"]]
    curves = np.load(OUT_ROOT / "real_bundle" / "curves.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, cell, grid, title in ((axes[0], "HUST/10-4", "v_grid_lfp", "HUST test cell (LFP)"),
                                  (axes[1], "XJTU/3C_battery-3", "v_grid_nmc", "XJTU test cell (NMC)")):
        idx = np.flatnonzero((cyc["cell"] == cell).to_numpy() & cyc["complete"].to_numpy())
        cap = cyc["capacity"].to_numpy()[idx]
        ref = np.median(cap[1:11])
        norm = matplotlib.colors.Normalize((100 * cap / ref).min(), min((100 * cap / ref).max(), 102))
        for k in idx[np.linspace(0, len(idx) - 1, 14).astype(int)]:
            q = curves["dis"][k]
            ok = np.isfinite(q)
            ax.plot(q[ok], curves[grid][ok], color=plt.cm.viridis(norm(100 * cyc["capacity"].iat[k] / ref)))
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="SoH (%)")
        ax.set_xlabel("discharged charge Q (Ah)"); ax.set_ylabel("voltage (V)"); ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "qv_curves.png"); plt.close(fig)


def ekf_vs_twin(b, eps=0.05):
    for cell in [c for c in b.manifest["splits"]["test"] if c.startswith("HUST/")]:
        for base, hist, tw, (t, v, i), cases in blind_cases(b.streams[b.streams.cell == cell], cell,
                                                            attacks={"current_gain_pct": (100 * eps,)},
                                                            modes=("start",), twin_kw=TWIN_KW, max_eval_cycles=15):
            if len(t) > 300:
                break
        else:
            continue
        break
    (_, _, _, _, v0, i0), (_, _, _, _, va, ia) = cases
    clean, att = ekf_trace(tw, t, v0, i0), ekf_trace(tw, t, va, ia)
    dr = tw.residual_mV(t, va, ia) - tw.residual_mV(t, v0, i0)
    q = np.cumsum(-tw.dis_sign * i0 * np.clip(np.diff(t, prepend=t[0]), 0, None)) / 3600.0
    dnu, dx, mins = 1000 * (att["nu"] - clean["nu"]), att["x"] - clean["x"], (t - t[0]) / 60
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(mins, dr, color="C0", label="twin residual, attacked minus clean")
    axes[0].plot(mins, dnu, color="C3", label="EKF innovation, attacked minus clean")
    axes[0].set_ylabel("mV"); axes[0].set_title("(a) departure caused by a 5% current gain error")
    axes[1].plot(mins, 1000 * dx, color="C3", label="EKF charge-offset estimate, attacked minus clean")
    axes[1].plot(mins, -1000 * eps * q, "k--", label=r"drift of the Coulomb count, $-\varepsilon q$")
    axes[1].set_ylabel("mAh"); axes[1].set_title("(b) the EKF state absorbs the drift")
    axes[2].plot(1000 * q, dr, ".", ms=2, color="C0")
    axes[2].set_xlabel("accumulated charge q (mAh)"); axes[2].set_ylabel("mV")
    axes[2].set_title("(c) twin departure grows with charge")
    for ax in axes[:2]:
        ax.set_xlabel("time in cycle (min)"); ax.legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "ekf_vs_twin.png"); plt.close(fig)


def residual_example(b, cell="XJTU/2C_battery-3"):
    cyc = cell_cycles(b.streams[b.streams.cell == cell], cell)
    ks = sorted(cyc)
    tw = fit_twin([cyc[ks[0]][:3], cyc[ks[1]][:3]], **TWIN_KW)
    t, v, i, _ = cyc[ks[2]]
    on = int(0.3 * len(t))
    vb = v.copy(); vb[on:] += 0.015
    m = (t - t[0]) / 60
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(m, v, lw=1); ax[0].set_title("XJTU test cell: measured voltage")
    ax[0].set_xlabel("time in cycle (min)"); ax[0].set_ylabel("voltage (V)"); ax[0].grid(alpha=0.3)
    ax[1].plot(m, tw.residual_mV(t, v, i, align_rows=slice(0, on)), lw=1, label="clean")
    ax[1].plot(m, tw.residual_mV(t, vb, i, align_rows=slice(0, on)), lw=1, label="+15 mV bias from 30% of the cycle")
    ax[1].axvline(m[on], color="k", ls="--", lw=0.8); ax[1].set_title("Twin residual (measured minus predicted)")
    ax[1].set_xlabel("time in cycle (min)"); ax[1].set_ylabel("mV"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "residual_example.png"); plt.close(fig)


def robustness():
    r = OUT_ROOT / "robustness"
    auc = pd.read_csv(r / "gap1_auc_ci.csv")
    h = auc[auc.dataset == "HUST"].reset_index(drop=True)
    labels = [f"{FAMILY[a][0]} {m:g}{(' ' + FAMILY[a][1]) if FAMILY[a][1] == 'mV' else FAMILY[a][1]}"
              if FAMILY[a][1] else FAMILY[a][0] for a, m in zip(h.attack, h.magnitude)]
    logo = pd.read_csv(r / "option2_logo_soh.csv").dropna(subset=["rmse"])
    logo = logo.assign(_k=logo.group.str.split("-").str[-1].map(lambda g: (0, int(g)) if g.isdigit() else (1, g))).sort_values(["dataset", "_k"])
    cv = pd.read_csv(r / "option1_cv_soh.csv")
    cv = cv[cv.model == "Gradient boosting"].groupby("dataset").rmse.mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(h))
    for off, d, col, lab in ((-0.17, "twin", "#1f77b4", "twin"), (0.17, "ekf", "#d62728", "EKF")):
        axes[0].errorbar(x + off, h[f"{d}_auc"], yerr=[h[f"{d}_auc"] - h[f"{d}_lo"], h[f"{d}_hi"] - h[f"{d}_auc"]],
                         fmt="o", color=col, capsize=3, label=lab)
    axes[0].axhline(0.5, color="gray", lw=0.8); axes[0].set_xticks(x, labels, rotation=55, ha="right")
    axes[0].set_ylabel("AUC (95% CI over test cells)"); axes[0].set_title("HUST test cells: twin and EKF")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].bar(range(len(logo)), logo.rmse, color=["#1f77b4" if d == "HUST" else "#ff7f0e" for d in logo.dataset])
    for ds, col in (("HUST", "#1f77b4"), ("XJTU", "#ff7f0e")):
        axes[1].axhline(cv[ds], color=col, ls="--", lw=1, label=f"{ds}: five-fold CV mean")
    names = [f"{d} group {g.split('-')[-1]}" for d, g in zip(logo.dataset, logo.group)]
    axes[1].set_xticks(range(len(logo)), names, rotation=55, ha="right")
    axes[1].set_ylabel("SoH RMSE (%)"); axes[1].set_title("Leave one protocol group out (SoH)")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "robustness.png"); plt.close(fig)


def tier_c_drift():
    res = pd.read_csv(OUT_ROOT / "m3_tier_c" / "tier_c_cycles.csv")
    thr = json.loads((OUT_ROOT / "m3_onset" / "onset_config.json").read_text())["thresholds"]
    thr = max(thr["HUST/twin"], thr["XJTU/twin"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for (ds, g), col in zip(res[res.soh.notna()].groupby("dataset"), ("C0", "C1", "C2", "C3")):
        axes[0].scatter(g.soh, g.r0_rel, s=5, alpha=0.5, color=col, label=DS.get(ds, ds))
        axes[1].scatter(g.soh, g.ocv_span_V, s=5, alpha=0.5, color=col)
        axes[2].scatter(g.soh, g.twin.clip(lower=0.5), s=5, alpha=0.5, color=col)
    axes[0].set_ylabel("fitted $R_0$ / first fitted $R_0$"); axes[1].set_ylabel("span of fitted OCV curve (V)")
    axes[2].set_ylabel("twin score of clean cycles"); axes[2].set_yscale("log")
    axes[2].axhline(thr, color="k", ls="--", lw=0.8)
    for ax in axes:
        ax.set_xlabel("SoH (%)"); ax.invert_xaxis(); ax.grid(alpha=0.3)
    axes[0].legend(markerscale=2)
    fig.tight_layout(); fig.savefig(OUT / "tier_c_drift.png"); plt.close(fig)


if __name__ == "__main__":
    robustness(); tier_c_drift()
    b = load_bundle(OUT_ROOT / "real_bundle")
    qv_curves(b); residual_example(b); ekf_vs_twin(b)
    print("written to", OUT)
