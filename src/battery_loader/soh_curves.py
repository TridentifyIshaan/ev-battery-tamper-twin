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

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .bundle import Bundle

SCALAR_FEATURES = ["temp_mean_C", "i_chg_mean_A", "i_dis_mean_A"]


def merged_cycles(cycles: pd.DataFrame, cap_ratio: float = 1.5, dur_ratio: float = 1.35,
                  window: int = 11) -> pd.Series:
    """True for cycles that are two (or more) test cycles segmented as one.

    Such a cycle moves about twice the charge of its neighbours over about twice their
    duration (e.g. SNL LFP cycle 3: 2.03 Ah over 6.5 h, against 1.0 Ah over 3.1 h), so
    its capacity is not a capacity measurement and would give SoH near 200 %. A cycle is
    flagged when both its capacity and its duration exceed the given multiples of the
    rolling median (``window`` cycles, centred) of the same cell."""
    c = cycles.sort_values(["cell", "cycle"])
    roll = lambda s: s.rolling(window, center=True, min_periods=3).median()   # noqa: E731
    cap_med = c.groupby("cell")["capacity"].transform(roll)
    dur_med = c.groupby("cell")["duration_s"].transform(roll)
    flag = (c["capacity"] > cap_ratio * cap_med) & (c["duration_s"] > dur_ratio * dur_med)
    return flag.reindex(cycles.index).fillna(False).astype(bool)


def reference_capacity(cycles: pd.DataFrame) -> pd.Series:
    """Per-cell reference capacity: median of complete cycles 2-11 (chronological),
    leaving out merged cycles (see :func:`merged_cycles`)."""
    c = cycles.assign(_ok=cycles["complete"] & ~merged_cycles(cycles))

    def ref(g: pd.DataFrame) -> float:
        cap = g.loc[g["_ok"], "capacity"].to_numpy()
        return float(np.median(cap[1:11])) if len(cap) >= 4 else float("nan")
    return c.sort_values("cycle").groupby("cell")[["capacity", "_ok"]].apply(ref)


def cycle_soh(cycles: pd.DataFrame) -> pd.Series:
    """SoH (%) of every cycle against its cell's reference capacity; NaN for merged cycles."""
    soh = 100.0 * cycles["capacity"] / cycles["cell"].map(reference_capacity(cycles))
    return soh.mask(merged_cycles(cycles))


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
    c["soh"] = cycle_soh(c)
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
    return features_from_curves(b.chg[rows], b.dis[rows], frame[SCALAR_FEATURES].to_numpy(np.float64), band)


def features_from_curves(chg: np.ndarray, dis: np.ndarray, scalars: np.ndarray, band: CurveBand) -> np.ndarray:
    """``curve_features`` for curves given directly: (N, grid) charge and discharge
    Q(V) arrays and the (N, 3) scalars in ``SCALAR_FEATURES`` order."""
    parts = []
    for curves, mask in ((chg, band.chg), (dis, band.dis)):
        if mask.sum() >= 2:
            q = curves[:, mask].astype(np.float64)
            q = q - q[:, :1]                       # relative to the window start: no absolute capacity
            parts += [q[:, 1:], np.diff(q, axis=1)]
    parts.append(np.asarray(scalars, np.float64))
    return np.hstack(parts)


def stream_curves(t: np.ndarray, v: np.ndarray, i: np.ndarray, dis_sign: float, grid: np.ndarray,
                  rest_frac: float = 0.02) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Charge and discharge Q(V) of one recorded cycle rebuilt from its samples, with the
    mean charge and discharge current. Charge moved is the current integrated over time,
    so a manipulated current or voltage reaches the SOH input the way it would on a BMS.
    Samples with |I| below ``rest_frac`` of the cycle's peak are treated as rest."""
    from .bundle import qv_curve
    ic = -dis_sign * np.asarray(i, np.float64)
    dt = np.diff(t, prepend=t[0])
    dt = np.where((dt > 0) & (dt < 3600), dt, 0.0)
    q = np.cumsum(np.abs(ic) * dt) / 3600.0
    floor = rest_frac * float(np.max(np.abs(ic))) if len(ic) else 0.0
    chg, dis = ic > floor, ic < -floor
    return (qv_curve(v[chg], q[chg], grid, rising=True), qv_curve(v[dis], q[dis], grid, rising=False),
            float(np.mean(np.abs(ic[chg]))) if chg.any() else np.nan,
            float(np.mean(np.abs(ic[dis]))) if dis.any() else np.nan)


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


__all__ = ["SCALAR_FEATURES", "merged_cycles", "reference_capacity", "cycle_soh", "label_cycles",
           "discharge_depth_index", "ica_features",
           "CurveBand", "choose_band", "curve_features", "features_from_curves", "stream_curves",
           "regression_metrics", "bootstrap_ci", "make_models",
           "drop_constant", "curve_tensor", "train_cnn"]


def curve_tensor(b: Bundle, frame: pd.DataFrame, band: CurveBand, length: int = 32) -> np.ndarray:
    """(N, C, length) input for a 1D CNN: for each window (charge, discharge) the
    relative charge curve and its increments resampled to ``length`` points, plus a
    mask channel; missing points are zero with mask 0."""
    rows = frame["row"].to_numpy()
    chans = []
    for curves, mask in ((b.chg, band.chg), (b.dis, band.dis)):
        if mask.sum() < 3:
            continue
        q = curves[rows][:, mask].astype(np.float64)
        q = q - q[:, :1]
        dq = np.diff(q, axis=1, prepend=q[:, :1])
        src = np.linspace(0, 1, q.shape[1])
        dst = np.linspace(0, 1, length)
        for arr in (q, dq):
            res = np.stack([np.interp(dst, src, np.nan_to_num(r, nan=0.0)) for r in arr])
            chans.append(res)
        m = np.stack([np.interp(dst, src, np.isfinite(r).astype(float)) for r in q])
        chans.append(m)
    return np.stack(chans, axis=1).astype(np.float32)


def train_cnn(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
              epochs: int = 40, seed: int = 0, device: Optional[str] = None, verbose: bool = False):
    """Small 1D CNN (published-style deep SOH estimator on partial curves), with
    per-channel standardization from training data and early stopping on validation."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(axis=(0, 2), keepdims=True)
    sd = X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    ym, ys = float(y_tr.mean()), float(y_tr.std() + 1e-6)
    net = nn.Sequential(
        nn.Conv1d(X_tr.shape[1], 32, 5, padding=2), nn.ReLU(),
        nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    xt = torch.tensor((X_tr - mu) / sd, device=dev)
    yt = torch.tensor((y_tr - ym) / ys, dtype=torch.float32, device=dev)
    xv = torch.tensor((X_va - mu) / sd, device=dev)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for k in range(0, len(xt), 512):
            idx = perm[k:k + 512].to(dev)
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(xv).squeeze(1).cpu().numpy() * ys + ym
        rmse = float(np.sqrt(np.mean((pv - y_va) ** 2)))
        if verbose:
            print(f"  epoch {ep + 1}: val RMSE {rmse:.3f}")
        if rmse < best - 1e-4:
            best, bad = rmse, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(torch.tensor((X - mu) / sd, device=dev)).squeeze(1).cpu().numpy() * ys + ym
    return predict, best
