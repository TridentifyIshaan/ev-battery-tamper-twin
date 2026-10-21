"""M3 v2: attack detection on real cell recordings with the per-cell physics twin.

Protocol (Notebook 14). For every cell, each stream cycle after the first two is an
evaluation cycle. The twin is fitted on the cell's two previous cycles (trusted,
accepted history) and predicts the evaluation cycle open-loop from current. Each
evaluation cycle is scored clean and under every attack; attacks start at 30 % of
the cycle (the first 30 % is the trusted stretch used for per-cycle alignment).

Detectors (higher score = more suspicious):

* ``twin``     - per-cell twin residual: standardized shift of the residual after
                 onset relative to the aligned trusted stretch, combined with a
                 two-sided CUSUM of the standardized residual.
* ``arx``      - baseline: one-step-ahead ARX predictor (V[k] from V[k-1], I[k],
                 I[k-1]) fitted on the same history; CUSUM of its innovations.
* ``limits``   - baseline: voltage outside the range seen in the history cycles
                 (tolerance = 1 % of that range).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .twin import CellTwin, _assemble, _current_terms, cell_cycles, fit_twin

ONSET = 0.3

#: attack family -> magnitudes
ATTACKS: Dict[str, Tuple[float, ...]] = {
    "voltage_bias_mV": (5, 10, 15, 25, 50, 100, 250),
    "voltage_drift_mV": (10, 25, 50, 100),
    "current_gain_pct": (1, 2, 5, 10, 25),
    "current_offset_pct": (0.5, 1, 2, 5),       # % of the cycle's peak |I|
    "voltage_freeze": (1,),
    "coordinated_pct": (2, 5, 10),              # current gain with matching ohmic voltage shift
}


def apply_attack(v: np.ndarray, i: np.ndarray, family: str, mag: float, onset: int,
                 r0: float) -> Tuple[np.ndarray, np.ndarray]:
    v, i = v.copy(), i.copy()
    seg = slice(onset, len(v))
    n = len(v) - onset
    if family == "voltage_bias_mV":
        v[seg] += mag / 1000.0
    elif family == "voltage_drift_mV":
        v[seg] += np.linspace(0, mag / 1000.0, n)
    elif family == "current_gain_pct":
        i[seg] *= 1 + mag / 100.0
    elif family == "current_offset_pct":
        i[seg] += np.nanmax(np.abs(i)) * mag / 100.0
    elif family == "voltage_freeze":
        v[seg] = v[onset]
    elif family == "coordinated_pct":
        di = i[seg] * mag / 100.0
        i[seg] += di
        v[seg] += r0 * di          # keeps the instantaneous ohmic relation consistent
    else:
        raise ValueError(family)
    return v, i


def _cusum_max(z: np.ndarray, k: float = 0.5) -> float:
    sp = sn = best = 0.0
    for x in z:
        sp = max(0.0, sp + x - k)
        sn = max(0.0, sn - x - k)
        best = max(best, sp, sn)
    return best


def _robust_z(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Standardize with the reference stretch's median and MAD (robust to the brief
    model-error spikes at the end-of-discharge knee and at charge start)."""
    med = float(np.median(ref))
    mad = 1.4826 * float(np.median(np.abs(ref - med)))
    return (x - med) / max(mad, 1e-3)


def operating_mask(v_ref: np.ndarray, v: np.ndarray, edge_frac: float) -> np.ndarray:
    """Rows inside the cell's normal voltage range, away from its extremes.

    The constant-voltage hold at the top of charge and the voltage collapse at the end
    of discharge are where a linear twin is least accurate; ``edge_frac`` of the
    history cycles' voltage range is excluded at each end (0 = keep every row)."""
    if edge_frac <= 0:
        return np.ones(len(v), dtype=bool)
    lo, hi = np.nanmin(v_ref), np.nanmax(v_ref)
    d = edge_frac * (hi - lo)
    return (v > lo + d) & (v < hi - d)


def twin_score(tw: CellTwin, t, v, i, onset: int, keep: Optional[np.ndarray] = None) -> float:
    """Robust shift of the twin residual after onset, combined with a CUSUM on
    block medians (blocks of ~20 samples absorb residual autocorrelation).
    ``keep`` restricts the test to rows in the cell's normal operating range."""
    a = slice(0, onset)
    r = tw.residual_mV(t, v, i, align_rows=a)
    if keep is not None and keep[:onset].sum() >= 10 and keep[onset:].sum() >= 10:
        z = _robust_z(r[onset:][keep[onset:]], r[a][keep[:onset]])
    else:
        z = _robust_z(r[onset:], r[a])
    blocks = np.array_split(z, max(1, len(z) // 20))
    zb = np.array([float(np.median(blk)) for blk in blocks if len(blk)])
    shift = abs(float(np.median(z))) * np.sqrt(len(zb))
    return max(shift, _cusum_max(zb))


def twin_features(tw: CellTwin, t, v, i, onset: int) -> Dict[str, float]:
    """Physical signature of the post-onset residual (inputs to M4/M5)."""
    a = slice(0, onset)
    r = tw.residual_mV(t, v, i, align_rows=a)
    base, post = r[a], r[onset:]
    sd = max(float(np.std(base)), 1e-3)
    tm = (t[onset:] - t[onset]) / 60.0
    slope = float(np.polyfit(tm, post, 1)[0]) if len(post) > 3 and np.ptp(tm) > 0 else 0.0
    i_post = i[onset:]
    dt = np.clip(np.diff(t, prepend=t[0]), 0, None)[onset:]
    q_post = np.cumsum(np.abs(i_post) * dt) / 3600.0
    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
    return {
        "res_shift_mV": float(np.mean(post) - np.mean(base)),
        "res_shift_z": float((np.mean(post) - np.mean(base)) / sd),
        "res_slope_mV_per_min": slope,
        "res_std_ratio": float(np.std(post) / sd),
        "res_corr_current": corr(post, i_post),
        "res_corr_charge": corr(post, q_post),
        "v_std_ratio": float(np.std(v[onset:]) / max(np.std(v[:onset]), 1e-6)),
        "twin_fit_rmse_mV": float(tw.fit_rmse_mV),
    }


def ekf_chi2_score(tw: CellTwin, t, v, i, onset: int, q_noise_frac: float = 1e-3, window: int = 20) -> float:
    """Baseline: extended Kalman filter with the twin as measurement model.

    State: the charge offset (state-of-charge error), a random walk. The filter
    re-estimates it from every voltage sample, as a BMS SOC observer would, and the
    detector is a windowed chi-square test on the normalized innovations. Score: the
    largest post-onset window mean of nu^2/S relative to the pre-onset median."""
    ic = -tw.dis_sign * np.asarray(i, float)
    q, on_charge, lp = _current_terms(t, ic, tw.taus, tw.hysteresis, tw.soc_resistance, tw.anchor_full)
    span = float(tw.knots[-1] - tw.knots[0])
    Qn = (q_noise_frac * span) ** 2
    Rn = max(tw.sigma_v, 1e-4) ** 2
    def h(k: int, x: float) -> float:
        X = _assemble(np.array([q[k] + x]), None if on_charge is None else on_charge[k:k + 1],
                      [c[k:k + 1] for c in lp], ic[k:k + 1], tw.knots, tw.soc_resistance)
        return float((X @ tw.coef)[0])
    x, P = 0.0, (0.1 * span) ** 2
    d = 1e-3 * span
    chi = np.empty(len(t))
    for k in range(len(t)):
        P += Qn
        hk = h(k, x)
        H = (h(k, x + d) - hk) / d
        S = H * P * H + Rn
        nu = v[k] - hk
        chi[k] = nu * nu / S
        K = P * H / S
        x += K * nu
        P = (1.0 - K * H) * P
    blocks = [chi[s0:s0 + window].mean() for s0 in range(0, len(chi) - window + 1, window // 2)]
    starts = np.arange(0, len(chi) - window + 1, window // 2)
    pre = [bl for bl, s0 in zip(blocks, starts) if s0 + window <= onset]
    post = [bl for bl, s0 in zip(blocks, starts) if s0 >= onset]
    if not post:
        return 0.0
    return float(max(post) / max(np.median(pre) if pre else 1.0, 1e-6))


@dataclass
class ARX:
    coef: np.ndarray
    sigma: float

    @staticmethod
    def fit(cycles) -> "ARX":
        Xs, ys = [], []
        for t, v, i in cycles:
            Xs.append(np.column_stack([v[:-1], i[1:], i[:-1], np.ones(len(v) - 1)]))
            ys.append(v[1:])
        X, y = np.vstack(Xs), np.concatenate(ys)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return ARX(coef, float(np.std(y - X @ coef)))

    def score(self, v, i, onset: int) -> float:
        X = np.column_stack([v[:-1], i[1:], i[:-1], np.ones(len(v) - 1)])
        e = (v[1:] - X @ self.coef) / max(self.sigma, 1e-6)
        return _cusum_max(e[onset - 1:] - np.mean(e[: onset - 1]))


def limits_score(hist_v: np.ndarray, v: np.ndarray, onset: int) -> float:
    lo, hi = np.nanmin(hist_v), np.nanmax(hist_v)
    tol = 0.01 * (hi - lo)
    seg = v[onset:]
    return float(max(np.nanmax(seg) - (hi + tol), (lo - tol) - np.nanmin(seg), 0.0) * 1000.0)


def evaluate_cell(streams: pd.DataFrame, cell: str, attacks: Dict[str, Tuple[float, ...]] = ATTACKS,
                  history: int = 2, twin_kw: Optional[dict] = None, max_eval_cycles: Optional[int] = None,
                  features: bool = False, ekf: bool = False, edge_frac: float = 0.0) -> List[dict]:
    """Scores of every detector on every evaluation cycle of one cell, clean and attacked."""
    cyc = cell_cycles(streams, cell)
    ks = sorted(cyc)
    rows: List[dict] = []
    evals = list(range(history, len(ks)))
    if max_eval_cycles is not None and len(evals) > max_eval_cycles:
        evals = [evals[j] for j in np.unique(np.linspace(0, len(evals) - 1, max_eval_cycles).round().astype(int))]
    dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks])
    typical = float(np.median(dur)) if len(dur) else 0.0
    regular = [k for k, d in zip(ks, dur) if typical > 0 and 0.5 * typical <= d <= 1.5 * typical]
    for j in evals:
        # history: the most recent regular-duration cycles before this one (skips
        # characterisation / check-up cycles whose profile differs)
        prev = [k for k in regular if k < ks[j]][-history:]
        if len(prev) < history:
            continue
        hist = [cyc[k][:3] for k in prev]
        if any(len(h[0]) < 20 for h in hist):
            continue
        try:
            tw = fit_twin(hist, **(twin_kw or {}))
            arx = ARX.fit(hist)
        except np.linalg.LinAlgError:
            continue
        hist_v = np.concatenate([h[1] for h in hist])
        r0 = float(abs(tw.coef[-1 - len(tw.taus)])) if len(tw.coef) > len(tw.taus) else 0.0
        t, v, i, _ = cyc[ks[j]]
        if len(t) < 40 or not np.isfinite(v).all() or not np.isfinite(i).all():
            continue
        onset = int(ONSET * len(t))
        base = {"cell": cell, "dataset": cell.split("/")[0], "cycle": ks[j], "fit_rmse_mV": tw.fit_rmse_mV}
        cases = [("clean", 0.0, v, i)] + [(f, m, *apply_attack(v, i, f, m, onset, r0))
                                         for f, ms in attacks.items() for m in ms]
        keep = operating_mask(hist_v, v, edge_frac)      # from the clean measured voltage's history range
        for fam, mag, vv, ii in cases:
            row = {**base, "attack": fam, "magnitude": mag,
                   "twin": twin_score(tw, t, vv, ii, onset, keep),
                   "arx": arx.score(vv, ii, onset),
                   "ekf": ekf_chi2_score(tw, t, vv, ii, onset) if ekf else np.nan,
                   "limits": limits_score(hist_v, vv, onset)}
            if features:
                row.update(twin_features(tw, t, vv, ii, onset))
            rows.append(row)
    return rows


def threshold_at_fpr(clean_scores: np.ndarray, fpr: float = 0.01) -> float:
    return float(np.quantile(np.asarray(clean_scores, float), 1 - fpr))


def roc_auc(clean: np.ndarray, attacked: np.ndarray) -> float:
    """Probability that an attacked cycle scores above a clean one (ties count half)."""
    clean, attacked = np.asarray(clean, float), np.asarray(attacked, float)
    allv = np.concatenate([clean, attacked])
    ranks = pd.Series(allv).rank().to_numpy()
    r_att = ranks[len(clean):].sum()
    n0, n1 = len(clean), len(attacked)
    return float((r_att - n1 * (n1 + 1) / 2) / (n0 * n1)) if n0 and n1 else float("nan")


#: attack family -> subsystem origin (for M5)
ORIGIN = {"clean": "NORMAL", "voltage_bias_mV": "SENSOR_VOLTAGE", "voltage_drift_mV": "SENSOR_VOLTAGE",
          "voltage_freeze": "CAN_BUS_COMM", "current_gain_pct": "SENSOR_CURRENT",
          "current_offset_pct": "SENSOR_CURRENT", "coordinated_pct": "COORDINATED"}

__all__ = ["ONSET", "ATTACKS", "ORIGIN", "apply_attack", "twin_score", "twin_features", "ekf_chi2_score", "ARX",
           "limits_score", "evaluate_cell", "threshold_at_fpr", "roc_auc", "multicycle_scores"]


def multicycle_scores(scores: pd.DataFrame, ref_clean: pd.DataFrame, detector: str = "twin",
                      n_cycles: int = 3, slack: float = 0.5) -> pd.DataFrame:
    """Accumulate per-cycle evidence over ``n_cycles`` successive evaluation cycles.

    A persistent attack corrupts the same sensor in every cycle. Each cycle's score is
    standardized with the clean reference (median / MAD per dataset, from validation)
    and summed by a one-sided CUSUM over sliding runs of ``n_cycles`` evaluation
    cycles of the same cell; the run's score is the CUSUM maximum. Returns one row per
    (cell, attack, magnitude, run start)."""
    stats = {}
    for ds, g in ref_clean.groupby("dataset"):
        x = g[detector].to_numpy(float)
        med = float(np.median(x))
        stats[ds] = (med, max(1.4826 * float(np.median(np.abs(x - med))), 1e-6))
    out = []
    for (cell, ds, att, mag), g in scores.groupby(["cell", "dataset", "attack", "magnitude"]):
        if ds not in stats:
            continue
        med, mad = stats[ds]
        z = ((g.sort_values("cycle")[detector].to_numpy(float)) - med) / mad
        for s0 in range(0, len(z) - n_cycles + 1):
            acc = best = 0.0
            for v in z[s0:s0 + n_cycles]:
                acc = max(0.0, acc + v - slack)
                best = max(best, acc)
            out.append({"cell": cell, "dataset": ds, "attack": att, "magnitude": mag, "start": s0, "score": best})
    return pd.DataFrame(out, columns=["cell", "dataset", "attack", "magnitude", "start", "score"])
