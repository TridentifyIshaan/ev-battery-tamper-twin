"""Cross-cell consistency checks on a simulated series string built from real cells.

In a series string every cell carries the same current, and an independent sensor
measures the pack voltage. Two practical defences follow:

* neighbour deviation: each cell's voltage against the median of the other cells;
* string sum: the pack voltage against the sum of the cell voltages.

The string used here is synthetic: its cells come from separate laboratory tests of
the same protocol group (same current profile), so the cells were never connected in
series. For every stored cycle position the member cycles are cut to their common
duration and put on one time grid; the string current is the median of the members'
measured currents, and the pack voltage is the sum of the cell voltages plus white
noise of an independent pack sensor.

All detectors are scored onset-free, like the detectors of ``detect.py``: the
reference statistics (median and MAD of the residual) come from the two previous
stored cycles only, and the whole cycle is scored with the block statistic of the
twin. A string score is the maximum over its cells where a detector scores cells
individually.
"""
from __future__ import annotations

import zlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .baselines import ChargeLookup
from .detect import HistoryReference, _blocks_score, apply_attack, onset_for, twin_score_blind
from .twin import CellTwin, cell_cycles, fit_twin

#: (name, family, magnitude, scope, pack): scope "cell" = one cell's voltage channel,
#: "pack" = the shared current sensor (and, for the coordinated attack, the voltage
#: of every cell). ``pack`` tells whether the pack-voltage frame is rewritten as well.
StringAttack = Tuple[str, str, float, str, bool]

DEFAULT_STRING_ATTACKS: Tuple[StringAttack, ...] = (
    ("voltage_bias_mV", "voltage_bias_mV", 25.0, "cell", False),
    ("voltage_bias_mV", "voltage_bias_mV", 50.0, "cell", False),
    ("voltage_drift_mV", "voltage_drift_mV", 50.0, "cell", False),
    ("voltage_freeze", "voltage_freeze", 1.0, "cell", False),
    ("current_gain_pct", "current_gain_pct", 2.0, "pack", False),
    ("current_gain_pct", "current_gain_pct", 5.0, "pack", False),
    ("current_gain_pct", "current_gain_pct", 10.0, "pack", False),
    ("current_offset_pct", "current_offset_pct", 2.0, "pack", False),
    ("coordinated_pct, pack sensor independent", "coordinated_pct", 5.0, "pack", False),
    ("coordinated_pct, pack sensor independent", "coordinated_pct", 10.0, "pack", False),
    ("coordinated_pct, pack frame rewritten", "coordinated_pct", 5.0, "pack", True),
    ("coordinated_pct, pack frame rewritten", "coordinated_pct", 10.0, "pack", True),
)

DETECTORS = ("twin", "soc_check", "neighbour", "string_sum")


def pick_members(groups: Dict[str, Sequence[str]], life: Dict[str, float], test: Sequence[str],
                 n_cells: int = 6) -> List[Tuple[str, List[str], List[str]]]:
    """Strings for the held-out evaluation: one per protocol group that has test cells.

    Returns ``(group, members, targets)``; ``targets`` are the test cells (the only
    cells that are ever attacked) and the other members are the cells of the group
    whose cycle life is closest to the mean life of the targets."""
    out = []
    test = set(test)
    for g, cells in sorted(groups.items()):
        targets = sorted(c for c in cells if c in test)
        if not targets:
            continue
        others = sorted((c for c in cells if c not in test),
                        key=lambda c: abs(life[c] - np.mean([life[t] for t in targets])))
        members = (targets + others)[:n_cells]
        if len(members) < n_cells:
            continue
        out.append((g, sorted(members), targets if len(targets) <= n_cells else targets[:n_cells]))
    return out


def sliding_members(cells: Sequence[str], life: Dict[str, float], n_cells: int = 6) -> List[List[str]]:
    """Clean validation strings: windows of ``n_cells`` over the group sorted by cycle life."""
    s = sorted(cells, key=lambda c: life[c])
    return [s[j:j + n_cells] for j in range(0, len(s) - n_cells + 1)]


def _regular(cyc: Dict[int, tuple]) -> List[int]:
    ks = sorted(cyc)
    dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks])
    typical = float(np.median(dur)) if len(dur) else 0.0
    return [k for k, d in zip(ks, dur) if typical > 0 and 0.5 * typical <= d <= 1.5 * typical]


def build_string_cycle(parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], dt: Optional[float] = None,
                       tol_a: float = 0.1, min_s: float = 300.0
                       ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Time grid, cell voltages (T, N), string current (T,) and window length (s).

    The members come from separate tests, so their currents agree only where their
    protocols do. The window is the prefix of the cycle in which every member's current
    stays within ``tol_a`` amperes of the median current; the string current is that
    median. Returns None if the prefix is shorter than ``min_s`` seconds."""
    ts = [np.asarray(t, float) - float(t[0]) for t, _, _ in parts]
    dt = dt or float(np.median([np.median(np.diff(t)) for t in ts]))
    grid = np.arange(0.0, min(t[-1] for t in ts), dt)
    v = np.column_stack([np.interp(grid, t, p[1]) for t, p in zip(ts, parts)])
    ii = np.column_stack([np.interp(grid, t, p[2]) for t, p in zip(ts, parts)])
    i_str = np.median(ii, axis=1)
    bad = np.max(np.abs(ii - i_str[:, None]), axis=1) > tol_a
    n_ok = int(np.argmax(bad)) if bad.any() else len(grid)
    if n_ok * dt < min_s:
        return None
    return grid[:n_ok], v[:n_ok], i_str[:n_ok], float(n_ok * dt)


def _neighbour_dev(v: np.ndarray) -> np.ndarray:
    """(T, N) deviation of every cell from the median of the other cells (mV)."""
    n = v.shape[1]
    dev = np.empty_like(v)
    for c in range(n):
        dev[:, c] = v[:, c] - np.median(np.delete(v, c, axis=1), axis=1)
    return dev * 1000.0


def _ref(x: np.ndarray) -> Tuple[float, float]:
    med = float(np.median(x))
    return med, max(1.4826 * float(np.median(np.abs(x - med))), 1e-3)


def _cycles_in_run(streams: pd.DataFrame, cell: str, run: Optional[int]):
    """{position: (t, V, I, T)} of one cell; with ``run`` only that run of consecutive
    cycles, relabelled 0, 1, 2, ... so that every member has the same positions."""
    if run is None:
        return cell_cycles(streams, cell)
    g = streams[(streams["cell"] == cell) & (streams["run"] == run)].copy()
    g["cycle"] = g["cycle"].rank(method="dense").astype(int) - 1
    return cell_cycles(g, cell)


def evaluate_string(streams: pd.DataFrame, members: Sequence[str], targets: Sequence[str],
                    attacks: Iterable[StringAttack] = DEFAULT_STRING_ATTACKS,
                    modes: Tuple[str, ...] = ("fixed30", "start", "random"), twin_kw: Optional[dict] = None,
                    max_eval_cycles: Optional[int] = 15, pack_noise_mV: Sequence[float] = (10.0, 0.0, 50.0),
                    seed: int = 0, string_id: str = "", run: Optional[int] = None) -> List[dict]:
    """Scores of every string detector on every evaluation cycle of one string.

    Each cycle is scored clean (``mode`` = "clean") and under every attack. Cell-scope
    attacks are applied to each target in turn (one cell's voltage channel). Pack-scope
    attacks change the shared current (and, for the coordinated attack, every cell's
    voltage by its own R0 times the current error). ``pack`` in the attack tuple says
    whether the pack-voltage frame is shifted by the sum of those voltage changes.

    The pack sensor is independent of the cell channels and has white noise of
    ``pack_noise_mV`` (a sequence): the first level gives the column ``string_sum`` and
    every level gives ``string_sum@<level>mV``."""
    twin_kw = twin_kw or {}
    cycs = {c: _cycles_in_run(streams, c, run) for c in members}
    if any(len(cycs[c]) < 3 for c in members):
        return []
    reg = {c: set(_regular(cycs[c])) for c in members}
    positions = sorted(set.intersection(*[set(cycs[c]) for c in members]))
    evals = [p for j, p in enumerate(positions) if j >= 2
             and all(p in reg[c] and positions[j - 1] in reg[c] and positions[j - 2] in reg[c] for c in members)]
    if max_eval_cycles is not None and len(evals) > max_eval_cycles:
        evals = [evals[j] for j in np.unique(np.linspace(0, len(evals) - 1, max_eval_cycles).round().astype(int))]
    attacks = list(attacks)
    rows: List[dict] = []
    n = len(members)
    for p in evals:
        j = positions.index(p)
        hist_pos = [positions[j - 2], positions[j - 1]]
        rng = np.random.default_rng([seed, int(p), zlib.crc32(string_id.encode())])
        # string windows of the two previous cycles and of the evaluated cycle
        hw = [build_string_cycle([cycs[c][k][:3] for c in members]) for k in hist_pos]
        cur = build_string_cycle([cycs[c][p][:3] for c in members])
        if cur is None or any(w is None for w in hw):
            continue
        # per-cell twins (fitted on the cell's own full history cycles), and every reference
        # statistic taken from the same windows of the history cycles
        twins: List[CellTwin] = []
        refs: List[HistoryReference] = []
        lookups, socref = [], []
        ok = True
        for ci, c in enumerate(members):
            hist = [cycs[c][k][:3] for k in hist_pos]
            try:
                tw = fit_twin(hist, **twin_kw)
            except np.linalg.LinAlgError:
                ok = False
                break
            r_h = np.concatenate([tw.residual_mV(w[0], w[1][:, ci], w[2]) for w in hw])
            med, mad = _ref(r_h)
            refs.append(HistoryReference(med, mad, 1.0, 0.0))
            twins.append(tw)
            lookups.append(ChargeLookup(hist, tw.dis_sign))
            first = ChargeLookup(hist[:1], tw.dis_sign)
            socref.append(_ref(first.disagreement(hw[1][0], hw[1][1][:, ci], hw[1][2])))
        if not ok:
            continue
        hn = [_neighbour_dev(w[1]) for w in hw]
        nref = [_ref(np.concatenate([h[:, c] for h in hn])) for c in range(n)]
        levels = tuple(float(x) for x in pack_noise_mV)
        sref = {lv: _ref(np.concatenate([rng.normal(0.0, lv, len(w[0])) for w in hw])) for lv in levels}
        t, v, i_str, window_s = cur
        noise = {lv: rng.normal(0.0, lv / 1000.0, len(t)) for lv in levels}
        r0 = [float(abs(tw.coef[-1 - len(tw.taus)])) for tw in twins]

        def cell_twin(c, vc, ic):
            return twin_score_blind(twins[c], refs[c], t, vc, ic, "none")

        def cell_soc(c, vc, ic):
            m, s = socref[c]
            return _blocks_score((lookups[c].disagreement(t, vc, ic) - m) / s)

        def string_scores(vv, ii, dpack, only=None):
            """Scores of all detectors; ``only`` = the one cell whose voltage changed."""
            cells = range(n) if only is None else [only]
            tw_s = {c: cell_twin(c, vv[:, c], ii) for c in cells}
            so_s = {c: cell_soc(c, vv[:, c], ii) for c in cells}
            if only is not None:
                tw_s = {**clean_tw, **tw_s}
                so_s = {**clean_soc, **so_s}
            dev = _neighbour_dev(vv)
            ne = max(_blocks_score((dev[:, c] - nref[c][0]) / nref[c][1]) for c in range(n))
            ss = {lv: _blocks_score(((noise[lv] + dpack + v.sum(axis=1) - vv.sum(axis=1)) * 1000.0
                                     - sref[lv][0]) / sref[lv][1]) for lv in levels}
            out = {"twin": max(tw_s.values()), "soc_check": max(so_s.values()), "neighbour": ne,
                   "string_sum": ss[levels[0]]}
            out.update({f"string_sum@{lv:g}mV": ss[lv] for lv in levels})
            return out

        clean_tw = {c: cell_twin(c, v[:, c], i_str) for c in range(n)}
        clean_soc = {c: cell_soc(c, v[:, c], i_str) for c in range(n)}
        zero = np.zeros(len(t))
        base = {"string": string_id, "run": -1 if run is None else int(run), "cycle": p, "n_cells": n,
                "window_s": window_s}
        rows.append({**base, "mode": "clean", "attack": "clean", "magnitude": 0.0, "target": "",
                     "onset_frac": np.nan, **string_scores(v, i_str, zero)})
        for mode in modes:
            for name, fam, mag, scope, pack_rewritten in attacks:
                if scope == "cell":
                    for tgt in targets:
                        c = list(members).index(tgt)
                        onset, dev_ = onset_for(mode, len(t), rng)
                        va, _ = apply_attack(v[:, c], i_str, fam, mag, onset, r0[c], dev_)
                        vv = v.copy()
                        vv[:, c] = va
                        rows.append({**base, "mode": mode, "attack": name, "magnitude": mag, "target": tgt,
                                     "onset_frac": onset / len(t), **string_scores(vv, i_str, zero, only=c)})
                else:
                    onset, dev_ = onset_for(mode, len(t), rng)
                    vv = v.copy()
                    dpack = zero.copy()
                    if fam == "whitebox_pct":
                        # White-box attacker: scales the shared current from the first sample and
                        # rewrites every cell's voltage through that cell's own fitted twin, so every
                        # per-cell twin residual is unchanged (onset ignored).
                        ia = i_str * (1.0 + mag / 100.0)
                        for c in range(n):
                            dv = twins[c].predict(t, ia) - twins[c].predict(t, i_str)
                            vv[:, c] = v[:, c] + dv
                            if pack_rewritten:
                                dpack = dpack + dv
                        rows.append({**base, "mode": mode, "attack": name, "magnitude": mag, "target": "",
                                     "onset_frac": 0.0, **string_scores(vv, ia, dpack)})
                        continue
                    ia = apply_attack(v[:, 0], i_str, fam, mag, onset, 0.0, dev_)[1]
                    if fam == "coordinated_pct":
                        for c in range(n):
                            dv = apply_attack(v[:, c], i_str, fam, mag, onset, r0[c], dev_)[0] - v[:, c]
                            vv[:, c] = v[:, c] + dv
                            if pack_rewritten:
                                dpack = dpack + dv
                    rows.append({**base, "mode": mode, "attack": name, "magnitude": mag, "target": "",
                                 "onset_frac": onset / len(t), **string_scores(vv, ia, dpack)})
    return rows


__all__ = ["DEFAULT_STRING_ATTACKS", "DETECTORS", "pick_members", "sliding_members", "build_string_cycle",
           "evaluate_string"]
