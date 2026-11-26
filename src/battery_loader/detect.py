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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .twin import CellTwin, _assemble, _current_terms, cell_cycles, fit_twin, r0_index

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
                 r0: float, developed: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Copy of (v, i) with the attack applied from sample ``onset`` to the end.

    ``developed`` marks an attack that began in an earlier cycle: a drift is then
    already at its final value from ``onset`` instead of ramping up to it."""
    v, i = v.copy(), i.copy()
    seg = slice(onset, len(v))
    n = len(v) - onset
    if family == "voltage_bias_mV":
        v[seg] += mag / 1000.0
    elif family == "voltage_drift_mV":
        v[seg] += mag / 1000.0 if developed else np.linspace(0, mag / 1000.0, n)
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


def ekf_trace(tw: CellTwin, t, v, i, q_noise_frac: float = 1e-3, r_scale: float = 1.0) -> Dict[str, np.ndarray]:
    """Per-sample internals of the charge-offset EKF: innovation ``nu`` (V), its
    variance ``S``, the state estimate ``x`` (Ah), the gain ``K`` and the measurement
    slope ``H`` (V/Ah)."""
    ic = -tw.dis_sign * np.asarray(i, float)
    q, on_charge, lp = _current_terms(t, ic, tw.taus, tw.hysteresis, tw.soc_resistance, tw.anchor_full)
    span = float(tw.knots[-1] - tw.knots[0])
    Qn = (q_noise_frac * span) ** 2
    Rn = r_scale * max(tw.sigma_v, 1e-4) ** 2
    def h(k: int, x: float) -> float:
        X = _assemble(np.array([q[k] + x]), None if on_charge is None else on_charge[k:k + 1],
                      [c[k:k + 1] for c in lp], ic[k:k + 1], tw.knots, tw.soc_resistance)
        return float((X @ tw.coef)[0])
    x, P = 0.0, (0.1 * span) ** 2
    d = 1e-3 * span
    out = {name: np.empty(len(t)) for name in ("nu", "S", "x", "K", "H")}
    for k in range(len(t)):
        P += Qn
        hk = h(k, x)
        H = (h(k, x + d) - hk) / d
        S = H * P * H + Rn
        nu = v[k] - hk
        K = P * H / S
        x += K * nu
        P = (1.0 - K * H) * P
        out["nu"][k], out["S"][k], out["x"][k], out["K"][k], out["H"][k] = nu, S, x, K, H
    return out


def ekf_batch(tw: CellTwin, t, v, i, q_noise_fracs: Sequence[float], r_scales: Sequence[float],
              x0: float = 0.0) -> Dict[str, np.ndarray]:
    """The charge-offset EKF of :func:`ekf_trace` run for many noise settings at once.

    ``q_noise_fracs`` and ``r_scales`` are paired (one filter per pair); ``x0`` is the
    initial charge offset (Ah), e.g. a deliberate initial state-of-charge error. Returns
    arrays of shape (n_settings, n_samples) for ``nu``, ``S``, ``x`` and ``K``. Same
    equations as ``ekf_trace``; only for twins without hysteresis branches or a
    charge-dependent R0, where the measurement function is an interpolation."""
    if tw.hysteresis or tw.soc_resistance:
        raise ValueError("ekf_batch needs a twin with hysteresis=False and soc_resistance=False")
    ic = -tw.dis_sign * np.asarray(i, float)
    q, _, lp = _current_terms(t, ic, tw.taus, False, False, tw.anchor_full)
    n_k = len(tw.knots)
    ocv = tw.coef[:n_k]
    rest = tw.coef[n_k] * ic + sum(tw.coef[n_k + 1 + j] * lp[j][:, 0] for j in range(len(lp)))
    span = float(tw.knots[-1] - tw.knots[0])
    Qn = (np.asarray(q_noise_fracs, float) * span) ** 2
    Rn = np.asarray(r_scales, float) * max(tw.sigma_v, 1e-4) ** 2
    m = len(Qn)
    x = np.full(m, float(x0))
    P = np.full(m, (0.1 * span) ** 2)
    d = 1e-3 * span
    out = {name: np.empty((m, len(t))) for name in ("nu", "S", "x", "K")}
    for k in range(len(t)):
        P = P + Qn
        hk = np.interp(q[k] + x, tw.knots, ocv) + rest[k]
        H = (np.interp(q[k] + x + d, tw.knots, ocv) + rest[k] - hk) / d
        S = H * P * H + Rn
        nu = v[k] - hk
        K = P * H / S
        x = x + K * nu
        P = (1.0 - K * H) * P
        out["nu"][:, k], out["S"][:, k], out["x"][:, k], out["K"][:, k] = nu, S, x, K
    return out


def chi2_blocks(nu: np.ndarray, S: np.ndarray, window: int = 20) -> np.ndarray:
    """Window means of nu^2/S (half-overlapping windows) along the last axis, as ``_ekf_blocks``."""
    chi = nu * nu / S
    starts = np.arange(0, chi.shape[-1] - window + 1, window // 2)
    return np.stack([chi[..., s0:s0 + window].mean(axis=-1) for s0 in starts], axis=-1) if len(starts) else \
        np.zeros(chi.shape[:-1] + (0,))


def _ekf_blocks(tw: CellTwin, t, v, i, q_noise_frac: float = 1e-3,
                window: int = 20, r_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Window means of the normalized innovations nu^2/S of the charge-offset EKF
    (half-overlapping windows) and their start rows."""
    tr = ekf_trace(tw, t, v, i, q_noise_frac, r_scale)
    chi = tr["nu"] * tr["nu"] / tr["S"]
    starts = np.arange(0, len(chi) - window + 1, window // 2)
    blocks = np.array([chi[s0:s0 + window].mean() for s0 in starts])
    return blocks, starts


def ekf_chi2_score(tw: CellTwin, t, v, i, onset: int, q_noise_frac: float = 1e-3, window: int = 20) -> float:
    """Baseline: extended Kalman filter with the twin as measurement model.

    State: the charge offset (state-of-charge error), a random walk. The filter
    re-estimates it from every voltage sample, as a BMS SOC observer would, and the
    detector is a windowed chi-square test on the normalized innovations. Score: the
    largest post-onset window mean of nu^2/S relative to the pre-onset median."""
    blocks, starts = _ekf_blocks(tw, t, v, i, q_noise_frac, window)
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

    def errors(self, v, i) -> np.ndarray:
        """One-step prediction errors, in units of the fit's residual standard deviation."""
        X = np.column_stack([v[:-1], i[1:], i[:-1], np.ones(len(v) - 1)])
        return (v[1:] - X @ self.coef) / max(self.sigma, 1e-6)

    def score(self, v, i, onset: int) -> float:
        e = self.errors(v, i)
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
    prev_r0 = None                      # previous fit's R0, the prior when twin_kw sets r0_weight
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
        base = {"cell": cell, "dataset": cell.split("/")[0], "cycle": ks[j], "fit_rmse_mV": tw.fit_rmse_mV,
                "r0_mohm": np.nan if prev_r0 is None else prev_r0 * 1000.0}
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


# ---------------------------------------------------------------- onset-free scoring
# The scores above standardise and align on the part of the evaluated cycle before a
# known onset. The scores below use no information about when an attack starts: every
# reference comes from the cell's earlier (history) cycles, and the whole evaluated
# cycle is scored.

#: where the attack starts in the evaluated cycle
ONSET_MODES = ("fixed30", "start", "random", "earlier")


def onset_for(mode: str, n: int, rng: np.random.Generator) -> Tuple[int, bool]:
    """(onset row, developed) for an onset mode: ``fixed30`` = 30 % of the cycle (the
    original protocol), ``start`` = first sample, ``random`` = uniform in [0, 90 %) of
    the cycle, ``earlier`` = began in a previous cycle (active from the first sample,
    drift already at its final value)."""
    if mode == "fixed30":
        return int(ONSET * n), False
    if mode == "start":
        return 0, False
    if mode == "random":
        return int(rng.uniform(0.0, 0.9) * n), False
    if mode == "earlier":
        return 0, True
    raise ValueError(mode)


def _blocks_score(z: np.ndarray) -> float:
    """Robust shift of block medians combined with a two-sided CUSUM (as twin_score)."""
    blocks = np.array_split(z, max(1, len(z) // 20))
    zb = np.array([float(np.median(blk)) for blk in blocks if len(blk)])
    shift = abs(float(np.median(z))) * np.sqrt(len(zb))
    return max(shift, _cusum_max(zb))


@dataclass
class HistoryReference:
    """Clean-behaviour statistics of each detector on the cell's history cycles."""
    twin_med: float
    twin_mad: float
    ekf_med: float
    arx_mean: float


def _align(align: str, n: int) -> Optional[slice]:
    if align == "cycle":
        return slice(0, n)
    if align == "none":
        return None
    raise ValueError(align)


def history_reference(tw: CellTwin, arx: "ARX", hist, align: str = "none", ekf: bool = True,
                      edge_frac: float = 0.0) -> HistoryReference:
    """Statistics of the twin residual, the EKF innovation windows and the ARX error
    on the history cycles (the cycles the twin and ARX were fitted on). With
    ``edge_frac`` > 0, rows near the history voltage extremes are left out."""
    hist_v = np.concatenate([v for _, v, _ in hist])
    r = np.concatenate([tw.residual_mV(t, v, i, align_rows=_align(align, len(t)))[operating_mask(hist_v, v, edge_frac)]
                        for t, v, i in hist])
    med = float(np.median(r))
    mad = max(1.4826 * float(np.median(np.abs(r - med))), 1e-3)
    ekf_med = float(np.median(np.concatenate([_ekf_blocks(tw, t, v, i)[0] for t, v, i in hist]))) if ekf else 1.0
    e = np.concatenate([arx.errors(v, i) for _, v, i in hist])
    return HistoryReference(med, mad, max(ekf_med, 1e-6), float(np.mean(e)))


def twin_score_blind(tw: CellTwin, ref: HistoryReference, t, v, i, align: str = "none",
                     keep: Optional[np.ndarray] = None) -> float:
    """Twin residual over the whole cycle (or the ``keep`` rows), standardised with the
    history statistics."""
    r = tw.residual_mV(t, v, i, align_rows=_align(align, len(t)))
    if keep is not None and keep.sum() >= 20:
        r = r[keep]
    return _blocks_score((r - ref.twin_med) / ref.twin_mad)


def ekf_score_blind(tw: CellTwin, ref: HistoryReference, t, v, i) -> float:
    """Largest EKF innovation window over the whole cycle relative to the history median."""
    blocks, _ = _ekf_blocks(tw, t, v, i)
    return float(np.max(blocks) / ref.ekf_med) if len(blocks) else 0.0


def _with_prior(twin_kw: Optional[dict], prev_r0: Optional[float]) -> dict:
    """Twin keyword arguments with the previous fit's R0 as prior (only when ``r0_weight`` is set)."""
    kw = dict(twin_kw or {})
    if kw.get("r0_weight", 0.0) > 0 and prev_r0 is not None:
        kw["r0_prior"] = prev_r0
    return kw


def _r0(tw: CellTwin) -> Optional[float]:
    r = r0_index(len(tw.knots), tw.hysteresis, tw.soc_resistance)
    return None if r is None else float(tw.coef[r])


def blind_cases(streams: pd.DataFrame, cell: str, attacks: Dict[str, Tuple[float, ...]] = ATTACKS,
                modes: Tuple[str, ...] = ONSET_MODES, history: int = 2, twin_kw: Optional[dict] = None,
                max_eval_cycles: Optional[int] = None, seed: int = 0):
    """Evaluation cycles of one cell with their history, fitted twin and attack cases.

    Yields ``(base, hist, tw, (t, v, i), cases)`` per evaluation cycle, where ``cases``
    lists ``(mode, family, magnitude, onset_frac, v, i)`` starting with the clean cycle.
    Every onset-free detector is scored on these cases, so all of them see the same
    cycles, histories, attacks and onsets."""
    import zlib
    cyc = cell_cycles(streams, cell)
    ks = sorted(cyc)
    evals = list(range(history, len(ks)))
    if max_eval_cycles is not None and len(evals) > max_eval_cycles:
        evals = [evals[j] for j in np.unique(np.linspace(0, len(evals) - 1, max_eval_cycles).round().astype(int))]
    dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks])
    typical = float(np.median(dur)) if len(dur) else 0.0
    regular = [k for k, d in zip(ks, dur) if typical > 0 and 0.5 * typical <= d <= 1.5 * typical]
    prev_r0 = None                      # previous fit's R0, the prior when twin_kw sets r0_weight
    for j in evals:
        prev = [k for k in regular if k < ks[j]][-history:]
        if len(prev) < history:
            continue
        hist = [cyc[k][:3] for k in prev]
        if any(len(h[0]) < 20 for h in hist):
            continue
        try:
            tw = fit_twin(hist, **_with_prior(twin_kw, prev_r0))
        except np.linalg.LinAlgError:
            continue
        prev_r0 = _r0(tw)
        r0 = float(abs(tw.coef[-1 - len(tw.taus)])) if len(tw.coef) > len(tw.taus) else 0.0
        t, v, i, _ = cyc[ks[j]]
        if len(t) < 40 or not np.isfinite(v).all() or not np.isfinite(i).all():
            continue
        rng = np.random.default_rng([seed, int(ks[j]), zlib.crc32(cell.encode())])
        cases = [("clean", "clean", 0.0, None, v, i)]
        for mode in modes:
            for f, ms in attacks.items():
                for m in ms:
                    onset, developed = onset_for(mode, len(t), rng)
                    cases.append((mode, f, m, onset / len(t), *apply_attack(v, i, f, m, onset, r0, developed)))
        base = {"cell": cell, "dataset": cell.split("/")[0], "cycle": ks[j], "fit_rmse_mV": tw.fit_rmse_mV,
                "r0_mohm": np.nan if prev_r0 is None else prev_r0 * 1000.0}
        yield base, hist, tw, (t, v, i), cases


def evaluate_cell_blind(streams: pd.DataFrame, cell: str, attacks: Dict[str, Tuple[float, ...]] = ATTACKS,
                        modes: Tuple[str, ...] = ONSET_MODES, history: int = 2, twin_kw: Optional[dict] = None,
                        max_eval_cycles: Optional[int] = None, aligns: Tuple[str, ...] = ("none",),
                        ekf: bool = True, seed: int = 0, edge_frac: float = 0.0) -> List[dict]:
    """Onset-free scores of every detector on every evaluation cycle of one cell.

    Same cycle selection and history as ``evaluate_cell``. Each cycle is scored clean
    (``mode`` = "clean") and under every attack in every onset mode. Twin scores are
    reported per alignment as ``twin_<align>``. With ``edge_frac`` > 0 the twin score
    leaves out rows whose clean measured voltage lies near the history voltage extremes
    (the mask is taken from the clean cycle, so an attack cannot move it)."""
    rows: List[dict] = []
    for base, hist, tw, (t, v, i), cases in blind_cases(streams, cell, attacks, modes, history, twin_kw,
                                                        max_eval_cycles, seed):
        try:
            arx = ARX.fit(hist)
        except np.linalg.LinAlgError:
            continue
        hist_v = np.concatenate([h[1] for h in hist])
        refs = {a: history_reference(tw, arx, hist, a, ekf=ekf and a == aligns[0], edge_frac=edge_frac)
                for a in aligns}
        keep = operating_mask(hist_v, v, edge_frac) if edge_frac > 0 else None
        ekf_med = refs[aligns[0]].ekf_med
        for mode, fam, mag, frac, vv, ii in cases:
            row = {**base, "mode": mode, "attack": fam, "magnitude": mag, "onset_frac": frac,
                   "arx": _cusum_max(arx.errors(vv, ii) - refs[aligns[0]].arx_mean),
                   "limits": limits_score(hist_v, vv, 0),
                   "ekf": float(np.max(_ekf_blocks(tw, t, vv, ii)[0]) / ekf_med) if ekf else np.nan}
            for a in aligns:
                row[f"twin_{a}"] = twin_score_blind(tw, refs[a], t, vv, ii, a, keep)
            rows.append(row)
    return rows


# ---------------------------------------------------------------- persistent attacks and the refit
#: how the twin's history is chosen when every cycle may be attacked
REFIT_STRATEGIES = ("oracle", "naive", "gated", "anchor")


def _regular_cycles(cyc: Dict[int, tuple]) -> List[int]:
    ks = sorted(cyc)
    dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks])
    typical = float(np.median(dur)) if len(dur) else 0.0
    return [k for k, d in zip(ks, dur) if typical > 0 and 0.5 * typical <= d <= 1.5 * typical
            and len(cyc[k][0]) >= 40 and np.isfinite(cyc[k][1]).all() and np.isfinite(cyc[k][2]).all()]


def _fit_and_reference(hist, twin_kw, align, prev: Optional[Dict[str, float]] = None, key: str = ""):
    """Fit a twin and its history reference; with ``prev`` the previous R0 of strategy
    ``key`` is used as prior (when ``twin_kw`` sets ``r0_weight``) and updated."""
    tw = fit_twin(hist, **_with_prior(twin_kw, None if prev is None else prev.get(key)))
    if prev is not None:
        prev[key] = _r0(tw)
    return tw, history_reference(tw, ARX.fit(hist), hist, align, ekf=False)


def sequence_scores(cyc: Dict[int, tuple], cell: str, family: Optional[str] = None, mag: float = 0.0,
                    start: int = 4, history: int = 2, twin_kw: Optional[dict] = None, align: str = "none",
                    gate_threshold: Optional[float] = None, ramp: float = 0.0,
                    recover_after: Optional[int] = None) -> List[dict]:
    """Onset-free twin scores along a cell's regular stored cycles under a persistent attack.

    The attack (``family``, ``mag``; None = clean run) is active on every received
    cycle from regular position ``start`` on, over the whole cycle and, for a drift,
    already at its final value. For each evaluated position the twin is refitted on
    ``history`` earlier cycles chosen by each strategy:

    * ``oracle``: the clean versions of the previous cycles (the assumption of the
      known-onset protocol; not available in practice);
    * ``naive``: the previous cycles as received, attacked or not;
    * ``gated``: the most recent received cycles whose own ``gated`` score was at or
      below ``gate_threshold`` (cycles that passed detection); only with a threshold;
    * ``anchor``: a twin fitted once on the cell's first ``history`` regular cycles
      and never refitted.

    * ``recover``: the gated twin with a recovery rule (only with ``gate_threshold`` and
      ``recover_after``): after ``recover_after`` consecutive rejected cycles the latest
      ``history`` received cycles are accepted as the new reference (a re-baseline event,
      ``recovered`` = True), so genuine ageing cannot lock the twin out for good.

    With ``ramp`` > 0 the magnitude grows by ``ramp`` for every attacked cycle after the
    first (a stealth drift: ``mag`` is the first cycle's magnitude).

    Returns one row per evaluated position with the score of each strategy."""
    reg = _regular_cycles(cyc)
    if len(reg) <= history:
        return []
    clean = [cyc[k][:3] for k in reg]
    tw0, _ = _fit_and_reference(clean[:history], twin_kw, align)
    r0 = float(abs(tw0.coef[-1 - len(tw0.taus)])) if len(tw0.coef) > len(tw0.taus) else 0.0
    received = []
    for pos, (t, v, i) in enumerate(clean):
        if family is not None and pos >= start:
            v, i = apply_attack(v, i, family, mag + ramp * (pos - start), 0, r0, developed=True)
        received.append((t, v, i))
    anchor = _fit_and_reference(received[:history], twin_kw, align)
    accepted = list(range(history))          # positions usable as gated history (start cycles assumed clean)
    acc_rec, rejected_run = list(range(history)), 0
    prev: Dict[str, float] = {k: _r0(anchor[0]) for k in ("oracle", "naive", "gated", "recover")}
    rows = []
    for pos in range(history, len(reg)):
        t, v, i = received[pos]
        row = {"cell": cell, "dataset": cell.split("/")[0], "position": pos, "cycle": reg[pos],
               "attack": family or "clean", "magnitude": mag if family else 0.0,
               "attacked": bool(family is not None and pos >= start), "since_start": pos - start}
        try:
            for name, hist in (("oracle", clean[pos - history:pos]), ("naive", received[pos - history:pos])):
                tw, ref = _fit_and_reference(hist, twin_kw, align, prev, name)
                row[name] = twin_score_blind(tw, ref, t, v, i, align)
            row["anchor"] = twin_score_blind(anchor[0], anchor[1], t, v, i, align)
            if gate_threshold is not None:
                tw, ref = _fit_and_reference([received[p] for p in accepted[-history:]], twin_kw, align, prev, "gated")
                row["gated"] = twin_score_blind(tw, ref, t, v, i, align)
                row["accepted"] = bool(row["gated"] <= gate_threshold)
                if row["accepted"]:
                    accepted.append(pos)
                if recover_after is not None:
                    hist_rec = [received[p] for p in acc_rec[-history:]]
                    tw, ref = _fit_and_reference(hist_rec, twin_kw, align, prev, "recover")
                    row["recover"] = twin_score_blind(tw, ref, t, v, i, align)
                    ok = bool(row["recover"] <= gate_threshold)
                    rejected_run = 0 if ok else rejected_run + 1
                    row["recovered"] = bool(not ok and rejected_run >= recover_after)
                    if ok:
                        acc_rec.append(pos)
                    elif row["recovered"]:
                        acc_rec += list(range(pos - history + 1, pos + 1))
                        rejected_run = 0
        except np.linalg.LinAlgError:
            continue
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

__all__ = ["ONSET", "ONSET_MODES", "onset_for", "HistoryReference", "history_reference", "twin_score_blind",
           "ekf_score_blind", "ekf_trace", "blind_cases", "evaluate_cell_blind", "REFIT_STRATEGIES", "sequence_scores",
           "ATTACKS", "ORIGIN", "apply_attack",
           "twin_score", "twin_features", "ekf_chi2_score", "ARX",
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
