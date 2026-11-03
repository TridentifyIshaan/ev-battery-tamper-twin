"""Additional detection baselines for the onset-free protocol (comment 12).

Every baseline is scored on the cases of ``detect.blind_cases``, so it sees exactly
the cycles, histories, attacks and onsets that the twin sees, takes its reference
only from the cell's history cycles (or, for the learned detector, from clean cycles
of the training cells), and scores the whole evaluated cycle.

* ``ekf_<name>`` - the charge-offset EKF of ``detect`` with a given process-noise
  share ``q_noise_frac`` and measurement-noise scale ``r_scale`` (a tuning grid).
* ``ekf_bias_<name>`` - an EKF whose state also holds a voltage-sensor bias and a
  current-sensor offset; the score is the largest window mean of the squared,
  normalised departure of those estimates from the values the filter settles on
  over the clean history cycles, relative to its median on those cycles.
* ``soc_check`` - Coulomb-counted charge against the charge read from the voltage
  through a lookup of (voltage, current) -> charge built from the history cycles,
  the classic state-of-charge disagreement check.
* ``cycle_features`` - per-cycle statistics of the raw telemetry (no twin), the
  input of an isolation-forest detector trained on clean training-cell cycles.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .detect import ATTACKS, ONSET_MODES, _blocks_score, _ekf_blocks, blind_cases
from .twin import CellTwin, _assemble, _current_terms


# ---------------------------------------------------------------- EKF with sensor-bias states
def _ekf_bias_track(tw: CellTwin, t, v, i, q_noise_frac: float = 1e-3, r_scale: float = 1.0,
                    bias_noise_V: float = 1e-4, offset_noise_frac: float = 1e-4) -> np.ndarray:
    """Per-sample estimates and variances [b, c, P_bb, P_cc] of an EKF with state
    [charge offset x (Ah), voltage bias b (V), current offset c (A)]. The measurement
    is the twin voltage at charge q + x - c * (t - t0) / 3600, plus b."""
    ic = -tw.dis_sign * np.asarray(i, float)
    q, on_charge, lp = _current_terms(t, ic, tw.taus, tw.hysteresis, tw.soc_resistance, tw.anchor_full)
    span = float(tw.knots[-1] - tw.knots[0])
    peak = max(float(np.nanmax(np.abs(ic))), 1e-6)
    tau = (np.asarray(t, float) - float(t[0])) / 3600.0
    Q = np.diag([(q_noise_frac * span) ** 2, bias_noise_V ** 2, (offset_noise_frac * peak) ** 2])
    Rn = r_scale * max(tw.sigma_v, 1e-4) ** 2

    def twin_v(k: int, qq: float) -> float:
        X = _assemble(np.array([qq]), None if on_charge is None else on_charge[k:k + 1],
                      [c[k:k + 1] for c in lp], ic[k:k + 1], tw.knots, tw.soc_resistance)
        return float((X @ tw.coef)[0])

    s = np.zeros(3)
    P = np.diag([(0.1 * span) ** 2, 0.05 ** 2, (0.05 * peak) ** 2])
    d = 1e-3 * span
    track = np.empty((len(t), 4))
    for k in range(len(t)):
        P = P + Q
        qq = q[k] + s[0] - s[2] * tau[k]
        hk = twin_v(k, qq) + s[1]
        dq = (twin_v(k, qq + d) - (hk - s[1])) / d
        H = np.array([dq, 1.0, -dq * tau[k]])
        S = float(H @ P @ H) + Rn
        K = P @ H / S
        s = s + K * (v[k] - hk)
        P = P - np.outer(K, H @ P)
        track[k] = (s[1], s[2], max(P[1, 1], 1e-18), max(P[2, 2], 1e-18))
    return track


def bias_reference(tracks) -> Tuple[float, float]:
    """Bias and offset the filter settles on over clean history cycles (median of the
    second half of each track): the twin's own model mismatch, not an attack."""
    tail = np.concatenate([tr[len(tr) // 2:] for tr in tracks])
    return float(np.median(tail[:, 0])), float(np.median(tail[:, 1]))


def bias_stat(track: np.ndarray, ref: Tuple[float, float], window: int = 20) -> np.ndarray:
    """Window means of the squared normalised departure of the bias and offset
    estimates from their clean-history values."""
    d = (track[:, 0] - ref[0]) ** 2 / track[:, 2] + (track[:, 1] - ref[1]) ** 2 / track[:, 3]
    starts = np.arange(0, len(d) - window + 1, window // 2)
    return np.array([d[s0:s0 + window].mean() for s0 in starts])


# ---------------------------------------------------------------- SoC (charge) disagreement check
def _charge(t, i, dis_sign: float) -> np.ndarray:
    dt = np.clip(np.nan_to_num(np.diff(t, prepend=t[0]), nan=0.0), 0.0, None)
    return np.cumsum(-dis_sign * np.asarray(i, float) * dt) / 3600.0


class ChargeLookup:
    """Charge read from (voltage, current) by nearest neighbours in the history cycles."""

    def __init__(self, hist, dis_sign: float, k: int = 5):
        from sklearn.neighbors import KNeighborsRegressor
        v = np.concatenate([h[1] for h in hist])
        i = np.concatenate([-dis_sign * np.asarray(h[2], float) for h in hist])
        q = np.concatenate([_charge(h[0], h[2], dis_sign) for h in hist])
        self.dis_sign = dis_sign
        self.scale = np.array([max(np.std(v), 1e-6), max(np.std(i), 1e-6)])
        self.knn = KNeighborsRegressor(n_neighbors=min(k, len(v))).fit(np.column_stack([v, i]) / self.scale, q)

    def disagreement(self, t, v, i) -> np.ndarray:
        """Coulomb-counted charge minus voltage-read charge (Ah) at every sample."""
        x = np.column_stack([v, -self.dis_sign * np.asarray(i, float)]) / self.scale
        return _charge(t, i, self.dis_sign) - self.knn.predict(x)


def soc_reference(hist, dis_sign: float) -> Tuple[float, float]:
    """Median and MAD of the disagreement on the second history cycle with a lookup
    built from the first (the check's self-consistency on clean data)."""
    e = ChargeLookup(hist[:1], dis_sign).disagreement(*hist[1])
    med = float(np.median(e))
    return med, max(1.4826 * float(np.median(np.abs(e - med))), 1e-6)


# ---------------------------------------------------------------- features for a learned detector
FEATURES = ["duration_h", "v_min", "v_max", "v_mean", "v_std", "v_p10", "v_p50", "v_p90", "i_min", "i_max",
            "i_absmean", "i_std", "q_in", "q_out", "e_in", "e_out", "dv_absmean", "dv_p95", "flat_share",
            "r_apparent", "corr_v_q"]


def cycle_features(t, v, i) -> Dict[str, float]:
    """Statistics of one cycle's raw telemetry, without any battery model."""
    t, v, i = np.asarray(t, float), np.asarray(v, float), np.asarray(i, float)
    dt = np.clip(np.diff(t, prepend=t[0]), 0.0, None)
    q = np.cumsum(i * dt) / 3600.0
    dv, di = np.diff(v), np.diff(i)
    step = np.abs(di) > 0.1 * max(np.nanmax(np.abs(i)), 1e-6)
    r_app = float(np.median(dv[step] / di[step])) if step.sum() >= 3 else 0.0
    return {
        "duration_h": float((t[-1] - t[0]) / 3600.0), "v_min": float(v.min()), "v_max": float(v.max()),
        "v_mean": float(v.mean()), "v_std": float(v.std()), "v_p10": float(np.percentile(v, 10)),
        "v_p50": float(np.percentile(v, 50)), "v_p90": float(np.percentile(v, 90)),
        "i_min": float(i.min()), "i_max": float(i.max()), "i_absmean": float(np.abs(i).mean()), "i_std": float(i.std()),
        "q_in": float(np.sum(np.clip(i, 0, None) * dt) / 3600.0),
        "q_out": float(np.sum(np.clip(-i, 0, None) * dt) / 3600.0),
        "e_in": float(np.sum(np.clip(i, 0, None) * v * dt) / 3600.0),
        "e_out": float(np.sum(np.clip(-i, 0, None) * v * dt) / 3600.0),
        "dv_absmean": float(np.abs(dv).mean()) if len(dv) else 0.0,
        "dv_p95": float(np.percentile(np.abs(dv), 95)) if len(dv) else 0.0,
        "flat_share": float(np.mean(dv == 0)) if len(dv) else 0.0, "r_apparent": r_app,
        "corr_v_q": float(np.corrcoef(v, q)[0, 1]) if np.std(v) > 0 and np.std(q) > 0 else 0.0,
    }


# ---------------------------------------------------------------- evaluation
def evaluate_cell_baselines(streams: pd.DataFrame, cell: str, attacks: Dict[str, Tuple[float, ...]] = ATTACKS,
                            modes: Tuple[str, ...] = ONSET_MODES, history: int = 2, twin_kw: Optional[dict] = None,
                            max_eval_cycles: Optional[int] = None, seed: int = 0,
                            ekf_grid: Optional[Dict[str, Tuple[float, float]]] = None,
                            bias_grid: Optional[Dict[str, Tuple[float, float]]] = None, soc_check: bool = True,
                            features: bool = True) -> List[dict]:
    """Baseline scores on the same cases as ``detect.evaluate_cell_blind``.

    ``ekf_grid`` maps a name to (q_noise_frac, r_scale) and gives one ``ekf_<name>``
    column each; ``bias_grid`` does the same for the bias EKF (``ekf_bias_<name>``);
    ``features`` adds the ``cycle_features`` columns."""
    rows: List[dict] = []
    for base, hist, tw, (t, v, i), cases in blind_cases(streams, cell, attacks, modes, history, twin_kw,
                                                        max_eval_cycles, seed):
        ref = {}
        for name, (qf, rs) in (ekf_grid or {}).items():
            ref[name] = max(float(np.median(np.concatenate([_ekf_blocks(tw, *h, q_noise_frac=qf, r_scale=rs)[0]
                                                            for h in hist]))), 1e-12)
        bref = {}
        for name, (qf, rs) in (bias_grid or {}).items():
            tracks = [_ekf_bias_track(tw, *h, qf, rs) for h in hist]
            bref[name] = bias_reference(tracks)
            ref["bias_" + name] = max(float(np.median(np.concatenate([bias_stat(tr, bref[name]) for tr in tracks]))),
                                      1e-12)
        if soc_check:
            lookup = ChargeLookup(hist, tw.dis_sign)
            soc_med, soc_mad = soc_reference(hist, tw.dis_sign)
        for mode, fam, mag, frac, vv, ii in cases:
            row = {**base, "mode": mode, "attack": fam, "magnitude": mag, "onset_frac": frac}
            for name, (qf, rs) in (ekf_grid or {}).items():
                row[f"ekf_{name}"] = float(np.max(_ekf_blocks(tw, t, vv, ii, q_noise_frac=qf, r_scale=rs)[0])
                                           / ref[name])
            for name, (qf, rs) in (bias_grid or {}).items():
                stat = bias_stat(_ekf_bias_track(tw, t, vv, ii, qf, rs), bref[name])
                row[f"ekf_bias_{name}"] = float(np.max(stat)) / ref["bias_" + name]
            if soc_check:
                row["soc_check"] = _blocks_score((lookup.disagreement(t, vv, ii) - soc_med) / soc_mad)
            if features:
                row.update(cycle_features(t, vv, ii))
            rows.append(row)
    return rows


def fit_isolation_forest(clean: pd.DataFrame, seed: int = 0):
    """Isolation forest per dataset on clean-cycle features; returns {dataset: model}."""
    from sklearn.ensemble import IsolationForest
    return {ds: IsolationForest(n_estimators=300, random_state=seed).fit(g[FEATURES].to_numpy(float))
            for ds, g in clean.groupby("dataset")}


def isolation_scores(models, df: pd.DataFrame) -> np.ndarray:
    """Anomaly score (higher = more anomalous) of every row with its dataset's model."""
    out = np.full(len(df), np.nan)
    for ds, idx in df.groupby("dataset").indices.items():
        if ds in models:
            out[idx] = -models[ds].score_samples(df.iloc[idx][FEATURES].to_numpy(float))
    return out


__all__ = ["evaluate_cell_baselines", "cycle_features", "FEATURES", "ChargeLookup", "soc_reference",
           "fit_isolation_forest", "isolation_scores", "ONSET_MODES"]
