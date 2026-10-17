"""Real-data evaluation helpers for Models M3-M6 (Notebooks 07-10).

Notebook 05 saves the real Tier V windows it trained on (``m2_*_windows.npz``,
normalized, in cell order) together with the normaliser, the cache manifest
(listing the cells of each split) and the trained M2 checkpoints. These helpers

* reload those windows in physical units with their cell, dataset and chemistry;
* calibrate a per-dataset M1 and M3 from **clean** windows only (training split
  for M1's physics limits, validation split for score thresholds and CUSUM), so
  no attacked data is ever used for tuning;
* inject the evaluation attacks into copies of held-out windows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .fusion_m3 import CUSUMDetector, M3HybridFusion
from .physics_m1 import ECMParams, M1Model, evaluate_m1_consistency, pulse_impedance
from .sequence_dataset import ChannelNormalizer

#: Cell chemistry of each Tier V dataset (Stanford and HUST: A123 LFP 18650;
#: XJTU: NCM 18650; Farasis: NMC pouch).
DATASET_CHEMISTRY = {"Stanford": "LFP", "HUST": "LFP", "XJTU": "NMC", "Farasis": "NMC"}

MACRO_FAMILIES = ["bias_injection", "drift_fdi", "thermal_spoof", "current_scaling", "stuck_at_freeze", "coordinated"]
MICRO_FAMILIES = ["micro_bias_15mV", "micro_drift_slow", "micro_current_scale_5pct"]


@dataclass
class RealWindows:
    norm: np.ndarray          # (N, L, 4) normalized, as M2 sees them
    raw: np.ndarray           # (N, L, 4) physical units [V, A, degC, s]
    soh: np.ndarray           # (N,) per-window SOH label, %
    cell: np.ndarray          # (N,) "Dataset/cell_id"
    dataset: np.ndarray       # (N,) dataset name
    chemistry: np.ndarray     # (N,) "LFP" / "NMC"
    pos_in_cell: np.ndarray   # (N,) window index within its cell (windows are in time order)


def load_real_windows(m2_dir: str | Path, split: str,
                      normalizer: Optional[ChannelNormalizer] = None) -> RealWindows:
    """Reload one split of Notebook 05's window cache with per-window cell identity.

    Windows are stored cell by cell in split order, an equal number per cell; cells
    that yielded no windows are dropped. Which cells those were is recovered from
    the window count, so the mapping is checked rather than assumed.
    """
    m2_dir = Path(m2_dir)
    manifest = json.loads((m2_dir / "m2_cache_manifest.json").read_text())
    if normalizer is None:
        normalizer = ChannelNormalizer.from_dict(json.loads((m2_dir / "m2_normalizer.json").read_text()))
    data = np.load(m2_dir / f"m2_{split}_windows.npz")
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.float32)
    cells = list(manifest[f"{split}_cells"])
    per = manifest["train_windows_per_cell"] if split == "train" else manifest["eval_windows_per_cell"]
    if len(y) % per != 0:
        raise ValueError(f"{split}: {len(y)} windows is not a multiple of {per} per cell")
    n_used = len(y) // per
    if n_used != len(cells):
        cells = _drop_skipped(cells, n_used, x, normalizer, per)
    cell = np.repeat(np.array(cells), per)
    raw = np.stack([normalizer.inverse_transform(w) for w in x]).astype(np.float32)
    dataset = np.array([c.split("/")[0] for c in cell])
    chem = np.array([DATASET_CHEMISTRY.get(d, "NMC") for d in dataset])
    pos = np.tile(np.arange(per), n_used)
    return RealWindows(x, raw, y, cell, dataset, chem, pos)


# Cells known to have been skipped by Notebook 05's final run (logged reason in parentheses).
KNOWN_SKIPPED = {"Stanford/FastCharge_000002_CH26_structure"}  # only 2 complete discharge cycles


def _drop_skipped(cells: List[str], n_used: int, x, normalizer, per) -> List[str]:
    kept = [c for c in cells if c not in KNOWN_SKIPPED]
    if len(kept) != n_used:
        raise ValueError(f"cannot map windows to cells: {len(cells)} cells, {n_used} with windows; "
                         "update KNOWN_SKIPPED from the Notebook 05 log")
    return kept


def window_frame(w: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"time_s": np.cumsum(np.nan_to_num(w[:, 3], nan=1.0)),
                         "voltage_V": w[:, 0], "current_A": w[:, 1], "temperature_C": w[:, 2]})


def discharge_vmax(w: np.ndarray) -> float:
    """Highest voltage on discharge rows (discharge = the current sign under which voltage falls)."""
    v, i = w[:, 0], w[:, 1]
    pos, neg = i > 0.5, i < -0.5
    dv = np.diff(v, prepend=v[0])
    rows = pos if (pos.any() and neg.any() and np.nanmean(dv[pos]) < np.nanmean(dv[neg])) else neg
    return float(np.nanmax(v[rows])) if rows.any() else float("nan")


@dataclass
class DatasetCalibration:
    dataset: str
    chemistry: str
    r0_ref: float
    tolerances: Dict[str, float]
    oracle_scales: Dict[str, float]
    discrepancy_offset: float = 0.0
    tau_discrepancy: float = 10.0
    anomaly_threshold: float = 0.55
    cusum_target: float = 0.0
    cusum_slack: float = 1.0
    cusum_h: float = 5.0
    val_clean_fpr: float = float("nan")
    notes: Dict[str, float] = field(default_factory=dict)

    def m1(self) -> M1Model:
        return M1Model(ecm=ECMParams(chemistry=self.chemistry, r0=self.r0_ref),
                       oracle_tolerances=dict(self.tolerances))

    def fusion(self, m2_model, device: str = "cpu", enable_cusum: bool = True, mode: str = "soft") -> M3HybridFusion:
        det = CUSUMDetector(target_mean=self.cusum_target, slack_k=self.cusum_slack,
                            threshold_h=self.cusum_h, alpha_current_var=0.0) if enable_cusum else None
        return M3HybridFusion(m1_model=self.m1(), m2_model=m2_model, device=device,
                              anomaly_threshold=self.anomaly_threshold, tau_discrepancy=self.tau_discrepancy,
                              mode=mode, enable_cusum=enable_cusum, cusum_detector=det,
                              oracle_scales=self.oracle_scales, discrepancy_offset=self.discrepancy_offset)


def calibrate_m1(dataset: str, train: RealWindows, q: float = 99.5) -> DatasetCalibration:
    """M1 resistance reference and physics limits from the dataset's clean training windows."""
    m = train.dataset == dataset
    w_all, y_all = train.raw[m], train.soh[m]
    chem = DATASET_CHEMISTRY.get(dataset, "NMC")
    r = np.array([pulse_impedance(w[:, 0], w[:, 1]) for w in w_all])
    fresh = np.isfinite(r) & (y_all >= 97)
    r0 = float(np.nanmedian(r[fresh])) if fresh.sum() >= 5 else float(np.nanmedian(r))
    base = M1Model(ecm=ECMParams(chemistry=chem, r0=r0))
    cvs = [evaluate_m1_consistency(window_frame(w), base) for w in w_all]
    errs = np.array([[c.charge_balance_error, c.energy_balance_error, c.thermal_rate_violation] for c in cvs])
    imp = np.array([c.impedance_ratio for c in cvs], dtype=float)
    thr = np.array([c.thermal_current_ratio for c in cvs], dtype=float)
    vmax = np.array([discharge_vmax(w) for w in w_all])
    names = ("charge", "energy", "thermal")
    tol = {k: float(np.nanpercentile(errs[:, j], q)) * 1.05 + 1e-4 for j, k in enumerate(names)}
    if np.isfinite(vmax).any():
        tol["v_ceiling"] = float(np.nanpercentile(vmax, q)) + 0.01
    lo_q = 100.0 - q
    if np.isfinite(imp).sum() >= 10:
        tol["min_impedance_ratio"] = float(np.nanpercentile(imp, lo_q)) * 0.95
    if np.isfinite(thr).sum() >= 10:
        tol["thermal_ratio_lo"] = float(np.nanpercentile(thr, lo_q)) * 0.95
        tol["thermal_ratio_hi"] = float(np.nanpercentile(thr, q)) * 1.05
    scales = {k: max(float(np.nanpercentile(errs[:, j], 75)), 0.1 * tol[k], 1e-4) for j, k in enumerate(names)}
    return DatasetCalibration(dataset, chem, r0, tol, scales,
                              notes={"train_windows": int(m.sum()), "fresh_windows": int(fresh.sum())})


def calibrate_m3(cal: DatasetCalibration, val: RealWindows, m2_model, device: str = "cpu",
                 target_fpr: float = 0.02) -> DatasetCalibration:
    """Score thresholds and CUSUM limits from the dataset's clean validation windows."""
    m = val.dataset == cal.dataset
    probe = cal.fusion(m2_model, device, enable_cusum=False)
    res = [probe.evaluate_window(w, n, float(y)) for w, n, y in zip(val.raw[m], val.norm[m], val.soh[m])]
    disc = np.array([r.discrepancy for r in res])
    cal.discrepancy_offset = float(np.median(disc))
    cal.tau_discrepancy = max(float(np.percentile(disc, 95) - cal.discrepancy_offset), 1.0)
    probe = cal.fusion(m2_model, device, enable_cusum=False)
    res = [probe.evaluate_window(w, n, float(y)) for w, n, y in zip(val.raw[m], val.norm[m], val.soh[m])]
    scores = np.array([r.anomaly_score for r in res])
    cal.anomaly_threshold = float(np.percentile(scores, 100 * (1 - target_fpr))) + 1e-6

    # CUSUM on the discrepancy: centred on the clean median, slack half a spread;
    # the alarm level is the smallest that keeps clean validation streams quiet.
    sigma = max(float(np.std(disc)), 1e-3)
    cal.cusum_target, cal.cusum_slack = cal.discrepancy_offset, 0.5 * sigma
    cells = val.cell[m]
    best_h = None
    for h in sigma * np.array([2, 3, 4, 5, 6, 8, 10, 15, 20]):
        det = CUSUMDetector(target_mean=cal.cusum_target, slack_k=cal.cusum_slack, threshold_h=h, alpha_current_var=0.0)
        alarms, prev = [], None
        for c, d in zip(cells, disc):
            if c != prev:
                det.reset()
                prev = c
            alarms.append(det.update(d)[1])
        if np.mean(alarms) <= target_fpr:
            best_h = h
            break
    cal.cusum_h = float(best_h if best_h is not None else sigma * 20)
    final = cal.fusion(m2_model, device, enable_cusum=True)
    flagged, prev = [], None
    for c, w, nrm, y in zip(cells, val.raw[m], val.norm[m], val.soh[m]):
        if c != prev:
            final.cusum_detector.reset()
            prev = c
        flagged.append(final.evaluate_window(w, nrm, float(y)).is_attack_flagged)
    cal.val_clean_fpr = float(np.mean(flagged))
    return cal


def inject_attack(w: np.ndarray, family: str) -> np.ndarray:
    """Apply one evaluation attack to a copy of a raw window [V, A, degC, s]."""
    a = w.copy()
    n = len(a)
    ramp = np.linspace(0, 1, n)
    if family == "bias_injection":
        a[:, 0] += 0.25
    elif family == "drift_fdi":
        a[:, 0] += 0.4 * np.sqrt(ramp)
    elif family == "thermal_spoof":
        a[:, 2] += 25.0 * ramp
    elif family == "current_scaling":
        a[:, 1] *= 2.5
    elif family == "stuck_at_freeze":
        a[n // 5:, 0] = a[n // 5, 0]
    elif family == "coordinated":
        a[:, 0] += 0.15
        a[:, 1] += 1.5
    elif family == "micro_bias_15mV":
        a[:, 0] += 0.015
    elif family == "micro_drift_slow":
        a[:, 0] += 0.025 * ramp
    elif family == "micro_current_scale_5pct":
        a[:, 1] *= 1.05
    elif family != "genuine_aging":
        raise ValueError(family)
    return a


__all__ = [
    "DATASET_CHEMISTRY", "MACRO_FAMILIES", "MICRO_FAMILIES", "RealWindows", "load_real_windows",
    "window_frame", "discharge_vmax", "DatasetCalibration", "calibrate_m1", "calibrate_m3", "inject_attack",
]
