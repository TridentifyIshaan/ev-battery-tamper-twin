"""Stand-in cell recordings for testing the real-data pipeline without the corpus.

Produces frames in the canonical loader schema that mimic how the Tier V datasets
differ: with or without ``cycle_index``, ``capacity_Ah`` and ``time_s``, either
current-sign convention, LFP or NMC, cell-to-cell parameter spread and capacity /
resistance fade. Used only by tests and dry runs; never for reported results.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .physics_m1 import ECMParams, M1Model

FORMATS = {
    "Stanford": dict(chem="LFP", cycle=True, capacity=True, time=False, discharge_negative=True),
    "HUST": dict(chem="LFP", cycle=True, capacity=True, time=True, discharge_negative=False),
    "XJTU": dict(chem="NMC", cycle=False, capacity=True, time=True, discharge_negative=True),
    "Farasis": dict(chem="NMC", cycle=False, capacity=False, time=True, discharge_negative=True),
}


def standin_cell(dataset: str, seed: int, n_cycles: int = 60, fade_to: float = 0.8,
                 dt_s: float = 10.0) -> pd.DataFrame:
    """One synthetic cell recording in ``dataset``'s format (CC charge, rest, pulsed discharge)."""
    fmt = FORMATS[dataset]
    rng = np.random.default_rng(seed)
    cap0 = (1.1 if fmt["chem"] == "LFP" else 2.0) * (1 + 0.03 * rng.standard_normal())
    base = ECMParams(chemistry=fmt["chem"])
    r0 = (0.02 if fmt["chem"] == "LFP" else 0.03) * (1 + 0.1 * rng.standard_normal())
    life_fade = np.linspace(1.0, fade_to, n_cycles) * (1 + 0.004 * rng.standard_normal(n_cycles))
    t0, rows = 0.0, []
    for k in range(n_cycles):
        cap = cap0 * life_fade[k]
        r0_k = r0 * (1 + 1.5 * (1 - life_fade[k]))
        ecm = ECMParams(**{**base.__dict__, "r0": r0_k})
        m1 = M1Model(ecm=ecm)
        i_chg = 1.0 * cap
        n_chg = int(0.85 * cap / i_chg * 3600 / dt_s)
        n_rest = 30
        n_dis = int(0.85 * cap / (1.0 * cap) * 3600 / dt_s)
        i_dis = np.where(np.sin(np.arange(n_dis) / 7.0) > -0.3, 1.0 * cap, 0.3 * cap)
        i_dis *= 0.85 * cap * 3600 / dt_s / i_dis.sum()          # discharge exactly 85 % of capacity
        cur = np.r_[np.full(n_chg, i_chg), np.zeros(n_rest), -i_dis]   # canonical: + charge
        soc = np.clip(0.08 + np.cumsum(cur) * dt_s / 3600 / cap, 0, 1)
        t = t0 + np.arange(len(cur)) * dt_s
        v = m1.predict_voltage(soc, cur, t) + rng.normal(0, 0.002, len(cur))
        temp = 25 + np.cumsum(cur ** 2 * r0_k * dt_s) / 60.0
        temp = 25 + (temp - 25) * np.exp(-np.arange(len(cur)) * dt_s / 4000) + rng.normal(0, 0.05, len(cur))
        step_cap = np.r_[np.cumsum(np.full(n_chg, i_chg)) * dt_s / 3600, np.full(n_rest, np.nan),
                         np.cumsum(i_dis) * dt_s / 3600]
        step_cap[n_chg:n_chg + n_rest] = step_cap[n_chg - 1]
        for j in range(len(cur)):
            rows.append((t[j], v[j], cur[j], temp[j], step_cap[j], k + 1))
        t0 = t[-1] + dt_s
    df = pd.DataFrame(rows, columns=["time_s", "voltage_V", "current_A", "temperature_C", "capacity_Ah", "cycle_index"])
    if not fmt["discharge_negative"]:
        df["current_A"] = -df["current_A"]
    if not fmt["cycle"]:
        df["cycle_index"] = np.nan
    if not fmt["capacity"]:
        df["capacity_Ah"] = np.nan
    if not fmt["time"]:
        df["time_s"] = np.nan
    return df


def standin_corpus(cells_per_dataset: int = 6, n_cycles: int = 60,
                   seed: int = 0) -> Tuple[Dict[str, pd.DataFrame], Dict[str, List[str]]]:
    """A small corpus of stand-in cells and a cell split (train / val / test)."""
    frames, splits = {}, {"train": [], "val": [], "test": []}
    for d_i, ds in enumerate(FORMATS):
        for c in range(cells_per_dataset):
            name = f"{ds}/standin_{c:02d}"
            frames[name] = standin_cell(ds, seed=seed + 100 * d_i + c, n_cycles=n_cycles)
            split = "test" if c == 0 else "val" if c == 1 else "train"
            splits[split].append(name)
    return frames, splits


__all__ = ["FORMATS", "standin_cell", "standin_corpus"]
