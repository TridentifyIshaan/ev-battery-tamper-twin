"""Per-cell physics twin (M1 v2): a cell-specific equivalent-circuit model learned
from the cell's own trusted cycles, used to predict terminal voltage from current.

Model (linear in its parameters, identified by ridge least squares):

    V[k] = OCV_branch(q[k]) + R0(q[k]) * I[k] + sum_j R_j * (I filtered with time constant tau_j)[k]

* ``q`` is the charge put in since the start of the cycle (Coulomb counting of the
  measured current), so OCV(q) is the cell's own voltage-vs-charge curve, represented
  by a piecewise-linear basis over q, with separate charge and discharge branches
  (hysteresis). This is what makes the twin current-sensitive:
  a falsified current changes q and therefore the predicted voltage.
* ``R0(q) * I`` is the ohmic drop (resistance varies with charge level); the low-pass filtered currents are the RC
  polarisation branches (fixed time constants, learned resistances).

The predictor is open loop over a cycle: it never uses measured voltage, so a
voltage bias or drift appears as a persistent residual, and a current error
accumulates through q. Residuals are reported in millivolts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_TAUS = (10.0, 60.0, 300.0)


def stitch_clock(t: np.ndarray) -> np.ndarray:
    """Make a clock monotonic (bridges per-step clock resets by the typical interval)."""
    t = np.asarray(t, dtype=np.float64)
    dt = np.diff(t, prepend=t[0])
    good = dt > 0
    med = float(np.median(dt[good])) if good.any() else 1.0
    dt = np.where(dt > 0, dt, med)
    dt[0] = 0.0
    return t[0] + np.cumsum(dt)


def discharge_sign(v: np.ndarray, i: np.ndarray) -> float:
    """+1/-1: the sign of current under which voltage falls."""
    thr = 0.05 * float(np.nanpercentile(np.abs(i), 99)) if np.isfinite(i).any() else 0.0
    pos, neg = i > thr, i < -thr
    dv = np.diff(v, prepend=v[0])
    if pos.any() and neg.any():
        return 1.0 if np.nanmean(dv[pos]) < np.nanmean(dv[neg]) else -1.0
    return -1.0


def _lowpass(x: np.ndarray, dt: np.ndarray, tau: float) -> np.ndarray:
    """First-order low-pass with variable sample interval (exact ZOH update)."""
    a = np.exp(-np.asarray(dt, float) / tau)
    try:
        from scipy.signal import lfilter
        if np.allclose(a, a[0], rtol=1e-3):           # uniform sampling: vectorised
            return lfilter([1.0 - a[0]], [1.0, -a[0]], x)
    except ImportError:  # pragma: no cover
        pass
    y = np.empty_like(x)
    acc = 0.0
    for k in range(len(x)):
        acc = a[k] * acc + (1.0 - a[k]) * x[k]
        y[k] = acc
    return y


def _current_terms(t: np.ndarray, i_charge: np.ndarray, taus: Sequence[float], hysteresis: bool,
                   soc_resistance: bool, anchor_full: bool = False):
    """Pieces of the design matrix that do not depend on the charge offset.

    With ``anchor_full`` the charge axis is measured from the cycle's fullest point
    (the peak of the Coulomb count, i.e. the end of charging), which is the same
    state of charge in every cycle of a CC-CV test; otherwise from the cycle start."""
    dt = np.clip(np.nan_to_num(np.diff(t, prepend=t[0]), nan=0.0), 0.0, None)
    q = np.cumsum(i_charge * dt) / 3600.0
    if anchor_full and len(q):
        q = q - float(np.max(q))
    on_charge = (_lowpass(i_charge, dt, 120.0) >= 0)[:, None] if hysteresis else None
    lp = [_lowpass(i_charge, dt, tau)[:, None] for tau in taus]
    return q, on_charge, lp


def _assemble(q, on_charge, lp, i_charge, knots, soc_resistance):
    qc = np.clip(q, knots[0], knots[-1])
    steps = np.diff(knots)
    if np.allclose(steps, steps.mean()):
        hat = np.maximum(0.0, 1.0 - np.abs(qc[:, None] - knots[None, :]) / steps.mean())
    else:   # uneven knots (edge_knots): piecewise-linear interpolation basis
        eye = np.eye(len(knots))
        hat = np.column_stack([np.interp(qc, knots, eye[j]) for j in range(len(knots))])
    cols = [hat * on_charge, hat * ~on_charge] if on_charge is not None else [hat]
    cols += [hat * i_charge[:, None]] if soc_resistance else [i_charge[:, None]]
    return np.hstack(cols + lp)


def design_matrix(t: np.ndarray, i_charge: np.ndarray, knots: np.ndarray,
                  taus: Sequence[float] = DEFAULT_TAUS, q_offset: float = 0.0,
                  hysteresis: bool = True, soc_resistance: bool = False,
                  anchor_full: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Regressors [hat(q; knots)..., I, lowpass_tau(I)...] and q (Ah since cycle start).

    ``i_charge`` is current with positive = charging."""
    # piecewise-linear (hat) basis over q: a flexible OCV(q) between knots; with
    # hysteresis, separate charge/discharge branches chosen by the slow current
    q, on_charge, lp = _current_terms(t, i_charge, taus, hysteresis, soc_resistance, anchor_full)
    q = q + q_offset
    return _assemble(q, on_charge, lp, i_charge, knots, soc_resistance), q


@dataclass
class CellTwin:
    knots: np.ndarray
    coef: np.ndarray
    dis_sign: float
    sigma_v: float                     # residual std on the fit data (V)
    taus: Tuple[float, ...] = DEFAULT_TAUS
    fit_rmse_mV: float = float("nan")
    hysteresis: bool = True
    soc_resistance: bool = False
    anchor_full: bool = False
    info: Dict = field(default_factory=dict)

    def predict(self, t: np.ndarray, i: np.ndarray, q_offset: float = 0.0) -> np.ndarray:
        X, _ = design_matrix(t, -self.dis_sign * i, self.knots, self.taus, q_offset,
                             self.hysteresis, self.soc_resistance, self.anchor_full)
        return X @ self.coef

    def residual_mV(self, t: np.ndarray, v: np.ndarray, i: np.ndarray,
                    align_rows: Optional[slice] = None, n_grid: int = 61) -> np.ndarray:
        """Measured minus predicted voltage (mV). With ``align_rows``, the charge offset
        (each cycle starts at a slightly different state of charge) is chosen to best
        match the measured voltage over that trusted stretch first."""
        ic = -self.dis_sign * i
        q, on_charge, lp = _current_terms(t, ic, self.taus, self.hysteresis, self.soc_resistance, self.anchor_full)
        best = 0.0
        if align_rows is not None:
            span = self.knots[-1] - self.knots[0]
            best_err = np.inf
            for off in np.linspace(-0.4 * span, 0.4 * span, n_grid):
                X = _assemble(q[align_rows] + off, None if on_charge is None else on_charge[align_rows],
                              [c[align_rows] for c in lp], ic[align_rows], self.knots, self.soc_resistance)
                err = float(np.nanmean((v[align_rows] - X @ self.coef) ** 2))
                if err < best_err:
                    best, best_err = float(off), err
        X = _assemble(q + best, on_charge, lp, ic, self.knots, self.soc_resistance)
        return (v - X @ self.coef) * 1000.0


def fit_twin(cycles: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], n_knots: int = 20,
             ridge: float = 1e-4, taus: Sequence[float] = DEFAULT_TAUS,
             dis_sign: Optional[float] = None, hysteresis: bool = True,
             soc_resistance: bool = False, anchor_full: bool = False, edge_knots: int = 0,
             edge_width: float = 0.1, r0_min: Optional[float] = None, r0_prior: Optional[float] = None,
             r0_weight: float = 0.0) -> CellTwin:
    """Fit a cell twin on trusted cycles, each given as (t [s], V, I) in time order.

    ``r0_min`` (e.g. 0.0) bounds the ohmic resistance from below, and ``r0_weight`` > 0
    pulls it towards ``r0_prior`` (normally the cell's previous fitted R0); see
    :func:`_solve`. All three are off by default, which reproduces the earlier fits.

    ``edge_knots`` > 0 adds that many extra OCV knots inside each end of the charge
    range (the outer ``edge_width`` share), where the voltage bends sharply near the
    cut-off voltages; the default fits evenly spaced knots only."""
    if dis_sign is None:
        v_all = np.concatenate([c[1] for c in cycles])
        i_all = np.concatenate([c[2] for c in cycles])
        dis_sign = discharge_sign(v_all, i_all)
    qs = []
    for t, v, i in cycles:
        dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
        q = np.cumsum(-dis_sign * i * dt) / 3600.0
        qs.append(q - q.max() if anchor_full else q)
    q_all = np.concatenate(qs)
    lo, hi = np.nanpercentile(q_all, 0.5), np.nanpercentile(q_all, 99.5)
    if not np.isfinite(lo) or hi - lo <= 1e-6:
        lo, hi = float(np.nanmin(q_all)), float(np.nanmax(q_all)) + 1e-3
    knots = np.linspace(lo, hi, n_knots)
    if edge_knots > 0:
        w = edge_width * (hi - lo)
        extra = np.concatenate([np.linspace(lo, lo + w, edge_knots + 2)[1:-1],
                                np.linspace(hi - w, hi, edge_knots + 2)[1:-1]])
        knots = np.unique(np.round(np.concatenate([knots, extra]), 12))
    Xs, ys = [], []
    for t, v, i in cycles:
        X, _ = design_matrix(t, -dis_sign * i, knots, taus, 0.0, hysteresis, soc_resistance, anchor_full)
        ok = np.isfinite(v) & np.isfinite(X).all(axis=1)
        Xs.append(X[ok])
        ys.append(v[ok])
    X, y = np.vstack(Xs), np.concatenate(ys)
    coef, r0_info = _solve(X, y, ridge, r0_index(len(knots), hysteresis, soc_resistance), r0_min, r0_prior, r0_weight)
    res = y - X @ coef
    return CellTwin(knots, coef, float(dis_sign), float(np.std(res)), tuple(taus),
                    float(np.sqrt(np.mean(res ** 2)) * 1000.0), hysteresis, soc_resistance, anchor_full,
                    {"n_rows": int(len(y)), "edge_knots": edge_knots, **r0_info})


def r0_index(n_knots: int, hysteresis: bool, soc_resistance: bool) -> Optional[int]:
    """Column of the ohmic resistance R0 in the design matrix (None when R0 varies with charge)."""
    if soc_resistance:
        return None
    return 2 * n_knots if hysteresis else n_knots


def _solve(X: np.ndarray, y: np.ndarray, ridge: float, r: Optional[int], r0_min: Optional[float],
           r0_prior: Optional[float], r0_weight: float) -> Tuple[np.ndarray, Dict]:
    """Ridge least squares with optional constraints on the R0 coefficient (column ``r``).

    * ``r0_prior``, ``r0_weight``: adds ``r0_weight * sum(X[:, r]**2) * (R0 - r0_prior)**2``
      to the loss, i.e. a pull towards the prior as strong as ``r0_weight`` times the
      data's own weight on that column (dimensionless; 0 = off).
    * ``r0_min``: lower bound on R0. The loss is convex, so if the unbounded optimum lies
      below the bound the bounded optimum has R0 exactly at the bound; the other
      coefficients are then refitted with R0 held there."""
    n = len(y)
    A = X.T @ X + ridge * n * np.eye(X.shape[1])
    rhs = X.T @ y
    info: Dict = {}
    if r is not None and r0_prior is not None and r0_weight > 0 and np.isfinite(r0_prior):
        w = r0_weight * float(A[r, r])
        A[r, r] += w
        rhs[r] += w * r0_prior
        info["r0_prior"] = float(r0_prior)
    coef = np.linalg.solve(A, rhs)
    if r is not None:
        info["r0_unbounded"] = float(coef[r])
        if r0_min is not None and coef[r] < r0_min:
            keep = np.arange(X.shape[1]) != r
            Ak = A[np.ix_(keep, keep)]
            rk = rhs[keep] - A[keep, r] * r0_min
            coef = np.empty(X.shape[1])
            coef[keep] = np.linalg.solve(Ak, rk)
            coef[r] = r0_min
            info["r0_at_bound"] = True
    return coef, info


def cell_cycles(streams: pd.DataFrame, cell: str) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """{cycle: (t, V, I, T)} for one cell's stream cycles, each on a monotonic clock."""
    g = streams[streams["cell"] == cell]
    out = {}
    for k, c in g.groupby("cycle", sort=True):
        t = stitch_clock(c["time_s"].to_numpy(np.float64))
        out[int(k)] = (t, c["voltage_V"].to_numpy(np.float64), c["current_A"].to_numpy(np.float64),
                       c["temperature_C"].to_numpy(np.float64))
    return out


__all__ = ["DEFAULT_TAUS", "stitch_clock", "discharge_sign", "design_matrix", "CellTwin", "fit_twin", "r0_index",
           "cell_cycles"]
