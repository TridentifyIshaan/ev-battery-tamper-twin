"""Adaptive attackers against the per-cell twin (faculty comment 10).

The attacks of ``detect.ATTACKS`` are blind to the defence. Three smarter attackers:

* **OCV-consistent attacker.** Knows a typical open-circuit-voltage curve and a typical
  ohmic resistance of the chemistry (built here from the twins of *training* cells only,
  never from the attacked cell). It scales the current by (1 + eps) and moves the
  voltage so that the falsified pair stays consistent with the falsified charge:
  ``dV = OCV(q_falsified) - OCV(q_true) + R0 * (I_falsified - I_true)``.
* **Stealth drift.** A voltage bias that grows by a fixed number of millivolts per
  cycle, so that the change between consecutive cycles stays small (see
  ``detect.sequence_scores(ramp_mV=...)``).
* **Replay.** The voltage (``replay_v``) or voltage and current (``replay_vi``) of an
  earlier clean cycle of the same cell, stretched to the length of the current cycle.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .baselines import ChargeLookup, soc_reference
from .detect import ARX, _blocks_score, blind_cases, history_reference, twin_score_blind
from .twin import cell_cycles, fit_twin


class TypicalCell:
    """Chemistry-typical OCV(q) (Ah since cycle start, charge positive) and ohmic resistance."""

    def __init__(self, q_grid: np.ndarray, ocv: np.ndarray, r0: float):
        self.q_grid, self.ocv, self.r0 = np.asarray(q_grid, float), np.asarray(ocv, float), float(r0)

    def v(self, q: np.ndarray) -> np.ndarray:
        return np.interp(q, self.q_grid, self.ocv)


def build_typical_cell(streams: pd.DataFrame, train_cells: Sequence[str], twin_kw: Optional[dict] = None,
                       history: int = 2) -> TypicalCell:
    """Median OCV curve and resistance over the twins of training cells (first regular cycles)."""
    n_knots = 20
    curves, r0s, top = [], [], 0.0
    fits = []
    for c in train_cells:
        cyc = cell_cycles(streams, c)
        ks = sorted(cyc)
        if len(ks) < history:
            continue
        try:
            tw = fit_twin([cyc[k][:3] for k in ks[:history]], **(twin_kw or {}))
        except np.linalg.LinAlgError:
            continue
        if len(tw.coef) < n_knots + 1 or len(tw.knots) != n_knots:
            continue
        fits.append(tw)
        top = max(top, float(tw.knots[-1]))
    grid = np.linspace(0.0, top, 200)
    for tw in fits:
        curves.append(np.interp(grid, tw.knots, tw.coef[:n_knots]))
        r0s.append(abs(float(tw.coef[n_knots])))
    return TypicalCell(grid, np.median(np.array(curves), axis=0), float(np.median(r0s)))


def ocv_consistent_attack(t: np.ndarray, v: np.ndarray, i: np.ndarray, dis_sign: float, eps: float,
                          typ: TypicalCell, onset: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Falsify the current by a gain ``eps`` and the voltage consistently with a typical cell."""
    dt = np.clip(np.nan_to_num(np.diff(t, prepend=t[0]), nan=0.0), 0.0, None)
    i_f = i.copy()
    i_f[onset:] *= 1.0 + eps
    ic, ic_f = -dis_sign * i, -dis_sign * i_f
    q, q_f = np.cumsum(ic * dt) / 3600.0, np.cumsum(ic_f * dt) / 3600.0
    dv = typ.v(q_f) - typ.v(q) + typ.r0 * (ic_f - ic)
    v_f = v.copy()
    v_f[onset:] += dv[onset:]
    return v_f, i_f


def stretch(src: Tuple[np.ndarray, np.ndarray, np.ndarray], n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Voltage and current of a recorded cycle resampled to ``n`` samples over normalised time."""
    t, v, i = src
    u = (t - t[0]) / max(t[-1] - t[0], 1e-9)
    g = np.linspace(0.0, 1.0, n)
    return np.interp(g, u, v), np.interp(g, u, i)


def replay_onto(src: Tuple[np.ndarray, np.ndarray, np.ndarray], t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Voltage and current of a recorded cycle replayed onto the received cycle's timestamps.

    The recording is mapped by normalised *time* (the attacker substitutes each message with
    the recorded value at the same point of the cycle), so a replay keeps the recorded
    shape whatever the sampling pattern. :func:`stretch` instead puts the recording on a
    uniform grid of ``len(t)`` samples, which warps it when the received cycle is sampled
    irregularly (HUST logs on voltage change)."""
    ts, vs, is_ = src
    us = (ts - ts[0]) / max(ts[-1] - ts[0], 1e-9)
    t = np.asarray(t, float)
    u = (t - t[0]) / max(t[-1] - t[0], 1e-9)
    return np.interp(u, us, vs), np.interp(u, us, is_)


def repeat_score(hist: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], v: np.ndarray) -> float:
    """Closeness of a cycle's voltage to its closest history cycle (median |dV| in mV, negated):
    a replayed cycle matches a recorded one far better than any genuine cycle does."""
    best = np.inf
    for h in hist:
        hv, _ = stretch(h, len(v))
        best = min(best, float(np.median(np.abs(v - hv))) * 1000.0)
    return -best


class RepeatArchive:
    """Fingerprints of every cycle a cell has delivered, for a replay check against all of them.

    The two-cycle :func:`repeat_score` only compares with the twin's history, so a replay
    of an older cycle passes. Here each received cycle's voltage is resampled to
    ``n_points`` over normalised time and kept; a new cycle is compared with every stored
    fingerprint by

    * ``distance``: the smallest mean |dV| (mV) to any stored cycle, negated (higher =
      more like a recording). The mean, not the median: late-life cycles hold a constant
      voltage for over half the cycle, so two honest cycles agree exactly on most points;
    * ``correlation``: the largest Pearson correlation of the sample-to-sample voltage
      changes with any stored cycle (a replay reproduces the recorded noise, which an
      honest repeat of the same test protocol does not)."""

    def __init__(self, n_points: int = 256):
        self.n = n_points
        self.v: List[np.ndarray] = []

    def _fp(self, t: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = (t - t[0]) / max(t[-1] - t[0], 1e-9)
        return np.interp(np.linspace(0.0, 1.0, self.n), u, v)

    def add(self, t: np.ndarray, v: np.ndarray) -> None:
        self.v.append(self._fp(np.asarray(t, float), np.asarray(v, float)))

    def scores(self, t: np.ndarray, v: np.ndarray, upto: Optional[int] = None) -> Dict[str, float]:
        """Scores against the stored cycles (only the first ``upto`` of them, if given)."""
        stored = self.v if upto is None else self.v[:upto]
        if not stored:
            return {"distance": float("nan"), "correlation": float("nan")}
        f = self._fp(np.asarray(t, float), np.asarray(v, float))
        A = np.vstack(stored)
        dist = np.mean(np.abs(A - f), axis=1) * 1000.0
        da, df = np.diff(A, axis=1), np.diff(f)
        da = da - da.mean(axis=1, keepdims=True)
        df = df - df.mean()
        den = np.linalg.norm(da, axis=1) * max(float(np.linalg.norm(df)), 1e-12)
        corr = (da @ df) / np.maximum(den, 1e-12)
        return {"distance": -float(dist.min()), "correlation": float(corr.max())}


def adaptive_cell_scores(streams: pd.DataFrame, cell: str, typ: TypicalCell, twin_kw: Optional[dict] = None,
                         eps_list: Iterable[float] = (0.005, 0.01, 0.02, 0.05, 0.10, 0.25),
                         replay_gaps: Iterable[int] = (1, 4), max_eval_cycles: int = 15) -> List[dict]:
    """Twin, SoC-check and repeat scores of one cell's evaluation cycles: clean, OCV-consistent
    attacks (each gain, from the first sample) and replays of an earlier clean cycle."""
    cyc = cell_cycles(streams, cell)
    ks = sorted(cyc)
    rows: List[dict] = []
    for base, hist, tw, (t, v, i), _ in blind_cases(streams, cell, {}, (), 2, twin_kw, max_eval_cycles):
        pos = ks.index(base["cycle"])
        arx = ARX.fit(hist)
        ref = history_reference(tw, arx, hist, "none", ekf=False)
        look = ChargeLookup(hist, tw.dis_sign)
        smed, smad = soc_reference(hist, tw.dis_sign)

        def score(vv, ii, label, mag):
            rows.append({**base, "attack": label, "magnitude": mag,
                         "twin": twin_score_blind(tw, ref, t, vv, ii, "none"),
                         "soc_check": _blocks_score((look.disagreement(t, vv, ii) - smed) / smad),
                         "repeat": repeat_score(hist, vv)})

        score(v, i, "clean", 0.0)
        for eps in eps_list:
            vf, i_f = ocv_consistent_attack(t, v, i, tw.dis_sign, eps, typ)
            score(vf, i_f, "ocv_consistent_pct", 100.0 * eps)
        for gap in replay_gaps:
            if pos - gap < 0 or ks[pos - gap] not in cyc:
                continue
            src = cyc[ks[pos - gap]][:3]
            rv, ri = stretch(src, len(v))
            score(rv, i, "replay_v", float(gap))
            score(rv, ri, "replay_vi", float(gap))
    return rows


__all__ = ["TypicalCell", "build_typical_cell", "ocv_consistent_attack", "stretch", "repeat_score",
           "RepeatArchive", "replay_onto", "adaptive_cell_scores"]
