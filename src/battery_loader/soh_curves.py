"""M2 v2: SOH estimation from voltage-aligned charge / discharge curves.

Each cycle is described by its charge and discharge capacity-vs-voltage curves Q(V)
on a fixed voltage grid (from the real-data bundle). For each dataset the voltage
band used is the part of the grid covered by >= ``coverage`` of the training
cells' complete cycles, so every cycle is compared on the same voltage window.

Labels: SOH = cycle discharge capacity / the cell's reference capacity, where the
reference is the median of complete cycles 2-11 (the very first cycle is often a
formation or partial cycle). All model choices use training and validation cells
only; test cells are scored once.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .bundle import Bundle

SCALAR_FEATURES = ["temp_mean_C", "i_chg_mean_A", "i_dis_mean_A"]


def reference_capacity(cycles: pd.DataFrame) -> pd.Series:
    """Per-cell reference capacity: median of complete cycles 2-11 (chronological)."""
    def ref(g: pd.DataFrame) -> float:
        cap = g.loc[g["complete"], "capacity"].to_numpy()
        return float(np.median(cap[1:11])) if len(cap) >= 4 else float("nan")
    return cycles.sort_values("cycle").groupby("cell")[["capacity", "complete"]].apply(ref)


def discharge_depth_index(b: Bundle, rows: np.ndarray) -> np.ndarray:
    """Lowest voltage-grid index each cycle's discharge curve reaches (99 = no discharge curve)."""
    fin = np.isfinite(b.dis[rows])
    return np.where(fin.any(1), np.argmax(fin, axis=1), 99)


def label_cycles(b: Bundle, soh_range: Tuple[float, float] = (50.0, 110.0),
                 full_discharge: bool = True, depth_tol: int = 2) -> pd.DataFrame:
    """Cycles table with SOH labels; keeps complete cycles with plausible labels.

    With ``full_discharge`` a cycle's capacity is only used as a label if its
    discharge reached the dataset's deep-discharge voltage (25th percentile of the
    training cycles' lowest voltage, plus ``depth_tol`` grid steps): partial
    discharges measure less than the cell's capacity and would mislabel SOH."""
    c = b.cycles.copy()
    c["row"] = np.arange(len(c))
    c["soh"] = 100.0 * c["capacity"] / c["cell"].map(reference_capacity(c))
    keep = c["complete"] & c["soh"].between(*soh_range)
    if full_discharge:
        depth = discharge_depth_index(b, c["row"].to_numpy())
        c["depth_idx"] = depth
        limit = {ds: float(np.percentile(g.loc[keep.loc[g.index], "depth_idx"], 25)) + depth_tol
                 for ds, g in c[c["split"] == "train"].groupby("dataset")}
        keep &= c["depth_idx"] <= c["dataset"].map(limit).fillna(np.inf)
    return c[keep]


def ica_features(b: Bundle, frame: pd.DataFrame, band: CurveBand) -> np.ndarray:
    """Classic incremental-capacity (ICA) baseline: for each window, the height and
    voltage position of the dQ/dV peak and the charge moved across the window."""
    rows = frame["row"].to_numpy()
    feats = []
    for curves, mask in ((b.chg, band.chg), (b.dis, band.dis)):
        if mask.sum() >= 3:
            q = curves[rows][:, mask].astype(np.float64)
            q = q - q[:, :1]
            dq = np.abs(np.diff(q, axis=1))
            filled = np.nan_to_num(dq, nan=-np.inf)
            feats += [np.nanmax(dq, axis=1), np.argmax(filled, axis=1).astype(float), np.nanmax(np.abs(q), axis=1)]
    feats.append(frame["temp_mean_C"].to_numpy(np.float64))
    return np.column_stack(feats)


@dataclass
class CurveBand:
    chg: np.ndarray        # bool mask over the charge grid
    dis: np.ndarray        # bool mask over the discharge grid

    @property
    def size(self) -> int:
        return int(self.chg.sum() + self.dis.sum())


def _interior(mask: np.ndarray, trim: float) -> np.ndarray:
    """Drop the outer ``trim`` fraction of grid points at each end of a covered band."""
    idx = np.flatnonzero(mask)
    out = np.zeros_like(mask)
    if len(idx) < 4:
        return out
    k = int(round(trim * len(idx)))
    out[idx[k:len(idx) - k]] = True
    return out


def choose_band(b: Bundle, rows: np.ndarray, coverage: float = 0.9, trim: float = 0.2) -> CurveBand:
    """Partial voltage windows: grid points covered by >= ``coverage`` of the given
    (training) cycles, with the outer ``trim`` fraction removed at both ends.

    Trimming keeps the window away from the charge-start and discharge cut-off
    voltages, so the curve never contains the cycle's full capacity (the label)."""
    return CurveBand(_interior(np.isfinite(b.chg[rows]).mean(0) >= coverage, trim),
                     _interior(np.isfinite(b.dis[rows]).mean(0) >= coverage, trim))


def curve_features(b: Bundle, frame: pd.DataFrame, band: CurveBand) -> np.ndarray:
    """Partial-segment features: for the charge and the discharge window, the charge
    moved since the window's first voltage (Q(V) - Q(V_start)) and its increments
    (incremental capacity dQ/dV), plus temperature and mean currents."""
    rows = frame["row"].to_numpy()
    parts = []
    for curves, mask in ((b.chg, band.chg), (b.dis, band.dis)):
        if mask.sum() >= 2:
            q = curves[rows][:, mask].astype(np.float64)
            q = q - q[:, :1]                       # relative to the window start: no absolute capacity
            parts += [q[:, 1:], np.diff(q, axis=1)]
    parts.append(frame[SCALAR_FEATURES].to_numpy(np.float64))
    return np.hstack(parts)


def regression_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"), "n": int(len(y))}


def bootstrap_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, metric: str = "rmse",
                 n_boot: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """95 % CI of a metric, resampling whole cells (cycles of one cell are correlated)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        vals.append(regression_metrics(y[pick], p[pick])[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def make_models(seed: int = 0) -> Dict[str, object]:
    """Candidate estimators (fixed settings; chosen on validation, never on test)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "Ridge (linear)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Gradient boosting": make_pipeline(SimpleImputer(strategy="median"),
                                           HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05,
                                                                         max_leaf_nodes=31, l2_regularization=1.0,
                                                                         random_state=seed)),
    }


def drop_constant(X_train: np.ndarray, *others: np.ndarray) -> List[np.ndarray]:
    """Remove columns that are constant or all-missing in the training data."""
    with np.errstate(all="ignore"):
        keep = np.isfinite(X_train).any(0) & (np.nanstd(X_train, axis=0) > 1e-12)
    return [X_train[:, keep]] + [o[:, keep] for o in others]


__all__ = ["SCALAR_FEATURES", "reference_capacity", "label_cycles", "discharge_depth_index", "ica_features", "CurveBand", "choose_band",
           "curve_features", "regression_metrics", "bootstrap_ci", "make_models", "drop_constant"]
