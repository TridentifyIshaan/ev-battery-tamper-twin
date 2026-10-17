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
    y = np.empty_like(x)
    acc = 0.0
    a = np.exp(-dt / tau)
    for k in range(len(x)):
        acc = a[k] * acc + (1.0 - a[k]) * x[k]
        y[k] = acc
    return y


def design_matrix(t: np.ndarray, i_charge: np.ndarray, knots: np.ndarray,
                  taus: Sequence[float] = DEFAULT_TAUS, q_offset: float = 0.0,
                  hysteresis: bool = True, soc_resistance: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Regressors [hat(q; knots)..., I, lowpass_tau(I)...] and q (Ah since cycle start).

    ``i_charge`` is current with positive = charging."""
    dt = np.diff(t, prepend=t[0])
    dt = np.clip(np.nan_to_num(dt, nan=0.0), 0.0, None)
    q = np.cumsum(i_charge * dt) / 3600.0 + q_offset
    qc = np.clip(q, knots[0], knots[-1])
    # piecewise-linear (hat) basis over q: a flexible OCV(q) that interpolates between knots
    hat = np.maximum(0.0, 1.0 - np.abs(qc[:, None] - knots[None, :]) / np.diff(knots).mean())
    # Hysteresis: separate OCV(q) branches for charging and discharging (the branch is
    # set by the slow current, so short pulses do not flip it).
    if hysteresis:
        slow = _lowpass(i_charge, dt, 120.0)
        on_charge = (slow >= 0)[:, None]
        cols = [hat * on_charge, hat * ~on_charge]
    else:
        cols = [hat]
    cols += [hat * i_charge[:, None]] if soc_resistance else [i_charge[:, None]]
    cols += [_lowpass(i_charge, dt, tau)[:, None] for tau in taus]
    return np.hstack(cols), q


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
    info: Dict = field(default_factory=dict)

    def predict(self, t: np.ndarray, i: np.ndarray, q_offset: float = 0.0) -> np.ndarray:
        X, _ = design_matrix(t, -self.dis_sign * i, self.knots, self.taus, q_offset,
                             self.hysteresis, self.soc_resistance)
        return X @ self.coef

    def align(self, t: np.ndarray, v: np.ndarray, i: np.ndarray, rows: slice, n_grid: int = 61) -> float:
        """Charge offset that best matches the measured voltage over ``rows``.

        Each cycle starts at a slightly different state of charge; aligning on a
        trusted stretch (e.g. the start of the cycle) removes that offset."""
        span = self.knots[-1] - self.knots[0]
        best, best_err = 0.0, np.inf
        for off in np.linspace(-0.4 * span, 0.4 * span, n_grid):
            e = v[rows] - self.predict(t, i, off)[rows]
            err = float(np.nanmean(e ** 2))
            if err < best_err:
                best, best_err = float(off), err
        return best

    def residual_mV(self, t: np.ndarray, v: np.ndarray, i: np.ndarray,
                    align_rows: Optional[slice] = None) -> np.ndarray:
        off = self.align(t, v, i, align_rows) if align_rows is not None else 0.0
        return (v - self.predict(t, i, off)) * 1000.0


def fit_twin(cycles: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], n_knots: int = 20,
             ridge: float = 1e-4, taus: Sequence[float] = DEFAULT_TAUS,
             dis_sign: Optional[float] = None, hysteresis: bool = True,
             soc_resistance: bool = False) -> CellTwin:
    """Fit a cell twin on trusted cycles, each given as (t [s], V, I) in time order."""
    if dis_sign is None:
        v_all = np.concatenate([c[1] for c in cycles])
        i_all = np.concatenate([c[2] for c in cycles])
        dis_sign = discharge_sign(v_all, i_all)
    qs = []
    for t, v, i in cycles:
        dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
        qs.append(np.cumsum(-dis_sign * i * dt) / 3600.0)
    q_all = np.concatenate(qs)
    lo, hi = np.nanpercentile(q_all, 0.5), np.nanpercentile(q_all, 99.5)
    if not np.isfinite(lo) or hi - lo <= 1e-6:
        lo, hi = float(np.nanmin(q_all)), float(np.nanmax(q_all)) + 1e-3
    knots = np.linspace(lo, hi, n_knots)
    Xs, ys = [], []
    for t, v, i in cycles:
        X, _ = design_matrix(t, -dis_sign * i, knots, taus, 0.0, hysteresis, soc_resistance)
        ok = np.isfinite(v) & np.isfinite(X).all(axis=1)
        Xs.append(X[ok])
        ys.append(v[ok])
    X, y = np.vstack(Xs), np.concatenate(ys)
    A = X.T @ X + ridge * len(y) * np.eye(X.shape[1])
    coef = np.linalg.solve(A, X.T @ y)
    res = y - X @ coef
    return CellTwin(knots, coef, float(dis_sign), float(np.std(res)), tuple(taus),
                    float(np.sqrt(np.mean(res ** 2)) * 1000.0), hysteresis, soc_resistance,
                    {"n_rows": int(len(y))})


def cell_cycles(streams: pd.DataFrame, cell: str) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """{cycle: (t, V, I, T)} for one cell's stream cycles, each on a monotonic clock."""
    g = streams[streams["cell"] == cell]
    out = {}
    for k, c in g.groupby("cycle", sort=True):
        t = stitch_clock(c["time_s"].to_numpy(np.float64))
        out[int(k)] = (t, c["voltage_V"].to_numpy(np.float64), c["current_A"].to_numpy(np.float64),
                       c["temperature_C"].to_numpy(np.float64))
    return out


__all__ = ["DEFAULT_TAUS", "stitch_clock", "discharge_sign", "design_matrix", "CellTwin", "fit_twin", "cell_cycles"]
