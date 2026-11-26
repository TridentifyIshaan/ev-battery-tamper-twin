"""The fused open-loop detector: twin + SoC check + archive repeat check (+ string sum where a string exists).

Every component compares the received cycle with a reference that the received cycle
cannot correct: the twin and the SoC check with the cell's own earlier cycles, the repeat
check with every cycle the cell has delivered, the string sum with an independent pack
voltage. The components are complementary (Notebooks 23, 27, 28, 44): the twin is strongest
for attacks that start mid-cycle, the SoC check for current attacks present over a whole
cycle, the repeat check is the only one that sees replays, the string sum the only one that
sees a single cell's voltage channel against its neighbours.

**One false-alarm budget.** All component thresholds are set at a common quantile level
alpha of their clean validation scores, and alpha is chosen so that the *union* of the
alarms (an alarm if any component exceeds its threshold) is at the budget on the same
clean cycles. This is tighter than a Bonferroni split, because the components' false
alarms overlap. The decision is the union alarm; for ROC curves the fused score is the
largest -log10 tail probability of the components under their clean validation scores.
Components that are missing for a row (NaN, e.g. no string) are skipped, so the same
detector runs on single cells and on strings.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .adaptive import RepeatArchive, replay_onto
from .baselines import ChargeLookup, soc_reference
from .detect import (ARX, ATTACKS, ONSET_MODES, _blocks_score, blind_cases, chi2_blocks, ekf_batch,
                     history_reference, twin_score_blind)
from .twin import cell_cycles

#: components of the per-cell fused detector (string_sum is added where a string exists)
COMPONENTS = ("twin", "soc_check", "repeat")


@dataclass
class FusedDetector:
    components: Tuple[str, ...]
    thresholds: Dict[str, float]
    scales: Dict[str, float]
    alpha: float
    budget: float
    union_fpr: float
    info: Dict = field(default_factory=dict)
    _clean: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Fused score for ranking (ROC curves): the largest -log10 tail probability of the
        components under their clean validation distribution. Every component is on the same
        scale whatever its units or sign, so a component that moves the wrong way under an
        attack (the repeat distance under a voltage bias) cannot outrank the others. Beyond
        the largest clean value the tail is extended linearly in units of the component's
        clean median-to-threshold distance. Missing components contribute nothing."""
        out = np.full(len(df), 0.0)
        for c in self.components:
            if c not in df:
                continue
            ref = self._clean[c]
            n = len(ref)
            x = df[c].to_numpy(float)
            ge = n - np.searchsorted(ref, x, side="left")
            lp = -np.log10((1.0 + ge) / (n + 1.0))
            hi = x > ref[-1]
            lp[hi] = np.log10(n + 1.0) + (x[hi] - ref[-1]) / self.scales[c]
            out = np.maximum(out, np.where(np.isfinite(x), lp, 0.0))
        return out

    def alarm(self, df: pd.DataFrame) -> np.ndarray:
        """Union alarm: any component above its threshold (the calibrated decision rule)."""
        return self.which(df).any(axis=1).to_numpy()

    def which(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-component alarms (bool columns), to see which check raised the alarm."""
        return pd.DataFrame({c: df[c].to_numpy(float) > self.thresholds[c] for c in self.components if c in df},
                            index=df.index)

    def to_dict(self) -> Dict:
        return {"components": list(self.components), "thresholds": self.thresholds, "scales": self.scales,
                "alpha": self.alpha, "budget": self.budget, "union_fpr": self.union_fpr, **self.info}


def _union_fpr(clean: pd.DataFrame, comps, alpha: float) -> Tuple[float, Dict[str, float]]:
    thr = {c: float(np.nanquantile(clean[c].to_numpy(float), 1.0 - alpha)) for c in comps}
    alarm = np.zeros(len(clean), bool)
    for c in comps:
        x = clean[c].to_numpy(float)
        alarm |= np.isfinite(x) & (x > thr[c])
    return float(alarm.mean()), thr


def calibrate(clean: pd.DataFrame, components: Sequence[str] = COMPONENTS, budget: float = 0.01,
              iters: int = 60) -> FusedDetector:
    """Thresholds at a common quantile level chosen so the union alarm rate on ``clean`` is
    at most ``budget`` (bisection on the level)."""
    comps = tuple(c for c in components if c in clean and np.isfinite(clean[c].to_numpy(float)).any())
    lo, hi = 0.0, budget                       # union FPR is non-decreasing in alpha
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fpr, _ = _union_fpr(clean, comps, mid)
        lo, hi = (mid, hi) if fpr <= budget else (lo, mid)
    fpr, thr = _union_fpr(clean, comps, lo)
    scales = {}
    for c in comps:
        x = clean[c].to_numpy(float)
        med = float(np.median(x[np.isfinite(x)]))
        scales[c] = max(thr[c] - med, 1e-9)
    single = {c: float(np.mean(clean[c].to_numpy(float) > thr[c])) for c in comps}
    ref = {c: np.sort(clean[c].to_numpy(float)[np.isfinite(clean[c].to_numpy(float))]) for c in comps}
    return FusedDetector(comps, thr, scales, float(lo), budget, fpr,
                         {"component_fpr": single, "n_clean": len(clean)}, ref)


# ---------------------------------------------------------------- scoring every component on the same cases
REPLAY_GAPS = (1, 4, 10, 24)


def _received_sequence(stream: pd.DataFrame, cell: str) -> List[Tuple[int, int, tuple]]:
    """(run, cycle, (t, V, I)) of every usable cycle of the cell, in the order received."""
    seq = []
    groups = stream.groupby("run", sort=True) if "run" in stream else [(0, stream)]
    for r, part in groups:
        cyc = cell_cycles(part, cell)
        seq += [(int(r), k, cyc[k][:3]) for k in sorted(cyc)
                if len(cyc[k][0]) >= 40 and np.isfinite(cyc[k][1]).all() and np.isfinite(cyc[k][2]).all()]
    return seq


def evaluate_cell_fused(stream: pd.DataFrame, cell: str, attacks: Dict[str, Tuple[float, ...]] = ATTACKS,
                        modes: Tuple[str, ...] = ONSET_MODES, twin_kw: Optional[dict] = None,
                        replay_gaps: Sequence[int] = REPLAY_GAPS, history: int = 2, seed: int = 0,
                        repeat: str = "distance", ekf_settings: Optional[Dict[str, Tuple[float, float]]] = None,
                        extra_cases: Optional[Callable] = None, case_hook: Optional[Callable] = None) -> List[dict]:
    """Every per-cell component on the same cases: clean, the attacks of ``blind_cases`` in
    every onset mode, and replays of the cycle received ``gap`` cycles earlier (voltage only,
    and voltage with current). Runs (if the stream has a ``run`` column) are taken in order;
    the twin and SoC check use the two previous cycles of the run, the repeat archive every
    earlier cycle of the cell. ``repeat`` picks the archive score used as the ``repeat``
    component ("distance", "correlation" or "norm"); all three are kept as columns.
    ``repeat_norm`` = log10(the cell's typical nearest distance between honest cycles so
    far / this cycle's nearest distance), a scale-free version for datasets without
    validation cells, whose honest cycles may be far more alike (LFP plateaus).
    ``ekf_settings`` ({name: (q_noise_frac, r_scale)}) adds the onset-free chi-square score of
    the charge-offset EKF for each setting as ``ekf_<name>`` (closed-loop baselines).

    ``extra_cases(tw, t, v, i)`` returns more ``(mode, family, magnitude, onset_frac, v, i)``
    cases for each evaluated cycle (e.g. an adaptive attacker); ``case_hook(ctx)`` returns extra
    columns for each case, where ``ctx`` holds the twin, its history reference, the history
    cycles, the clean cycle and the received case (diagnosis features, repair)."""
    seq = _received_sequence(stream, cell)
    pos = {(r, k): p for p, (r, k, _) in enumerate(seq)}
    arch = RepeatArchive()
    for _, _, (t, v, _) in seq:
        arch.add(t, v)
    # each received cycle's own nearest distance to the earlier ones, and the cell's typical value so far:
    # the scale for a repeat score that transfers between datasets (``repeat_norm``)
    near = np.array([np.nan] + [-arch.scores(seq[p][2][0], seq[p][2][1], upto=p)["distance"]
                                for p in range(1, len(seq))])
    typical = pd.Series(near).expanding().median().shift(1).to_numpy()
    rows: List[dict] = []
    groups = stream.groupby("run", sort=True) if "run" in stream else [(0, stream)]
    for r, part in groups:
        for base, hist, tw, (t, v, i), cases in blind_cases(part, cell, attacks, modes, history, twin_kw, None, seed):
            p = pos.get((int(r), base["cycle"]))
            if p is None:
                continue
            try:
                ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
                look = ChargeLookup(hist, tw.dis_sign)
                smed, smad = soc_reference(hist, tw.dis_sign)
            except (np.linalg.LinAlgError, ValueError):
                continue
            if ekf_settings:
                qq = [q for q, _ in ekf_settings.values()]
                rr = [r_ for _, r_ in ekf_settings.values()]
                hist_blocks = [chi2_blocks(o["nu"], o["S"]) for o in (ekf_batch(tw, *h, qq, rr) for h in hist)]
                ekf_ref = np.maximum(np.median(np.concatenate(hist_blocks, axis=1), axis=1), 1e-12)
            rng = np.random.default_rng([seed, p, zlib.crc32(cell.encode())])
            all_cases = list(cases) + (list(extra_cases(tw, t, v, i)) if extra_cases else [])
            for gap in replay_gaps:
                if p - gap >= 0:
                    rv, ri = replay_onto(seq[p - gap][2], t)
                    all_cases.append(("replay", "replay_v", float(gap), 0.0, rv, i))
                    all_cases.append(("replay", "replay_vi", float(gap), 0.0, rv, ri))
                    all_cases.append(("replay", "replay_vi_noise2mV", float(gap), 0.0,
                                      rv + rng.normal(0.0, 0.002, len(rv)), ri))
            for mode, fam, mag, frac, vv, ii in all_cases:
                rep = arch.scores(t, vv, upto=p)
                rep["norm"] = float(np.log10(max(typical[p], 1e-4) / max(-rep["distance"], 1e-4))) \
                    if np.isfinite(typical[p]) and np.isfinite(rep["distance"]) else float("nan")
                rows.append({**base, "run": int(r), "position": p, "mode": mode, "attack": fam, "magnitude": mag,
                             "onset_frac": frac, "twin": twin_score_blind(tw, ref, t, vv, ii, "none"),
                             "soc_check": _blocks_score((look.disagreement(t, vv, ii) - smed) / smad),
                             "repeat_distance": rep["distance"], "repeat_correlation": rep["correlation"],
                             "repeat_norm": rep["norm"],
                             "repeat": rep[repeat]})
                if case_hook:
                    ctx = {"tw": tw, "ref": ref, "hist": hist, "t": t, "v": v, "i": i, "vv": vv, "ii": ii,
                           "mode": mode, "family": fam, "magnitude": mag, "onset_frac": frac}
                    rows[-1].update(case_hook(ctx))
                if ekf_settings:
                    o = ekf_batch(tw, t, vv, ii, qq, rr)
                    bl = chi2_blocks(o["nu"], o["S"])
                    sc = (bl.max(axis=1) if bl.shape[1] else np.zeros(len(qq))) / ekf_ref
                    rows[-1].update({f"ekf_{n}": float(x) for n, x in zip(ekf_settings, sc)})
    return rows


__all__ = ["COMPONENTS", "FusedDetector", "calibrate", "REPLAY_GAPS", "evaluate_cell_fused"]
