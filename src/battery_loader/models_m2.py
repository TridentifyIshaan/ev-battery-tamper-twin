"""M2 Data-Driven Model Library and Splitting Protocols.

Implements:
- Leak-free cell splitting honoring Farasis groups, SDU life phases, and Oxford grouping
- Tabular feature aggregation per telemetry window for Tree models (LightGBM, XGBoost)
- Regression evaluation metrics (MAE, RMSE, MAPE, R2)
- Baseline training harnesses
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .attacks import sample_windows
from .schema import CellRef, TrustTier


@dataclass
class DatasetSplits:
    train: list[CellRef]
    val: list[CellRef]
    test: list[CellRef]


def _extract_group_key(cell: CellRef) -> str:
    """Derive unique physical unit / group identifier for leak-free splitting."""
    # Farasis: group siblings must stay together
    if cell.dataset_id == "Farasis":
        if cell.group_id:
            return f"Farasis_grp_{cell.group_id}"
        # Parse group index from cell_id if pattern matches (e.g. '1_1_...' or 'PA-b1_...')
        return f"Farasis_{cell.cell_id.split('_')[0]}"

    # SDU: keep both life phases on the same side
    if cell.dataset_id == "SDU":
        # cell_id is like 'Primary_use_phase/12' or 'Second_life_phase/12'
        num = cell.cell_id.split("/")[-1]
        return f"SDU_cell_{num}"

    # Oxford: 8 physical cells across 2 076 files
    if cell.dataset_id == "Oxford":
        m = re.search(r"Cell(\d+)", cell.cell_id)
        if m:
            return f"Oxford_Cell{m.group(1)}"

    return f"{cell.dataset_id}_{cell.cell_id}"


def make_cell_splits(cells: Sequence[CellRef], train_frac: float = 0.7,
                     val_frac: float = 0.15, test_frac: float = 0.15,
                     seed: int = 42) -> DatasetSplits:
    """Split cells into train, validation, and test partitions without data leakage.

    Guarantees:
    - Cells sharing physical group/sibling status stay on the same side of any split.
    - Tier T calibration cells are refused (raises PermissionError to protect quarantine).
    """
    if not cells:
        return DatasetSplits([], [], [])

    # Quarantine check
    for c in cells:
        tier = c.meta.get("trust_tier")
        if tier is TrustTier.CALIBRATION:
            raise PermissionError(
                f"Attempted to include Tier T calibration cell {c} in M2 training/evaluation split. "
                "Quarantine violation: Tier T must only calibrate M1."
            )

    # Group cells by physical entity
    entity_to_cells: dict[str, list[CellRef]] = {}
    for c in cells:
        key = _extract_group_key(c)
        entity_to_cells.setdefault(key, []).append(c)

    unique_entities = sorted(entity_to_cells.keys())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_entities)

    n = len(shuffled)
    n_train = max(1, int(round(train_frac * n)))
    n_val = max(1, int(round(val_frac * n))) if n > 2 else 0

    train_keys = set(shuffled[:n_train])
    val_keys = set(shuffled[n_train:n_train + n_val])
    test_keys = set(shuffled[n_train + n_val:])

    train_cells, val_cells, test_cells = [], [], []
    for k in train_keys:
        train_cells.extend(entity_to_cells[k])
    for k in val_keys:
        val_cells.extend(entity_to_cells[k])
    for k in test_keys:
        test_cells.extend(entity_to_cells[k])

    return DatasetSplits(train=train_cells, val=val_cells, test=test_cells)


def extract_window_tabular_features(win: pd.DataFrame) -> dict[str, float]:
    """Extract a compact statistical and physical feature vector from a telemetry window."""
    feat: dict[str, float] = {}

    for col in ("voltage_V", "current_A", "temperature_C"):
        if col in win.columns and win[col].notna().any():
            vals = win[col].dropna().to_numpy(dtype="float64")
            feat[f"{col}_mean"] = float(np.mean(vals))
            feat[f"{col}_std"] = float(np.std(vals))
            feat[f"{col}_min"] = float(np.min(vals))
            feat[f"{col}_max"] = float(np.max(vals))
            feat[f"{col}_span"] = float(np.max(vals) - np.min(vals))
        else:
            feat[f"{col}_mean"] = float("nan")
            feat[f"{col}_std"] = float("nan")
            feat[f"{col}_min"] = float("nan")
            feat[f"{col}_max"] = float("nan")
            feat[f"{col}_span"] = float("nan")

    # Time span
    if "time_s" in win.columns and len(win["time_s"]) > 1:
        t = win["time_s"].dropna().to_numpy(dtype="float64")
        feat["duration_s"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    else:
        feat["duration_s"] = 0.0

    # Charge throughput
    if "current_A" in win.columns and "time_s" in win.columns and len(win) > 1:
        i = win["current_A"].to_numpy(dtype="float64")
        t = win["time_s"].to_numpy(dtype="float64")
        dt = np.diff(t, prepend=t[0])
        dt = np.where((dt < 0) | (dt > 100.0) | np.isnan(dt), 1.0, dt)
        feat["charge_throughput_Ah"] = float(np.sum(np.abs(i) * dt) / 3600.0)
    else:
        feat["charge_throughput_Ah"] = 0.0

    # Dynamic internal resistance
    if "internal_resistance_ohm" in win.columns and win["internal_resistance_ohm"].notna().any():
        r = win["internal_resistance_ohm"].dropna().to_numpy(dtype="float64")
        feat["ir_mean_ohm"] = float(np.mean(r))
        feat["ir_median_ohm"] = float(np.median(r))
    else:
        feat["ir_mean_ohm"] = float("nan")
        feat["ir_median_ohm"] = float("nan")

    return feat


def evaluate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate standard diagnostic regression metrics."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[valid]
    yp = y_pred[valid]

    if len(yt) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "r2": float("nan")}

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    # Mean Absolute Percentage Error (%)
    denom = np.where(np.abs(yt) < 1e-4, 1e-4, np.abs(yt))
    mape = float(np.mean(np.abs((yt - yp) / denom)) * 100.0)

    # R-squared
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
    }


# --------------------------------------------------------------------------
# Phase II Sequence and State-Space Model Exports
# --------------------------------------------------------------------------
from .sequence_dataset import (
    CANONICAL_CHANNELS,
    ChannelNormalizer,
    NormalizerStats,
    StreamingTelemetryDataset,
    TelemetryWindowDataset,
    build_m2_window_cache,
    extract_cell_windows,
    extract_raw_channel_matrix,
)
from .sequence_models import (
    BiLSTMAttention,
    DenseRegressionHead,
    GaussianNLLLoss,
    MambaSSM,
    TemporalConvNet,
)
from .training_m2 import (
    M2Trainer,
    TrainingHistory,
    auto_device,
    evaluate_sequence_model,
    get_current_rss_mb,
)


__all__ = [
    # Phase I Tabular & Splitting
    "DatasetSplits",
    "make_cell_splits",
    "extract_window_tabular_features",
    "evaluate_regression_metrics",
    "sample_windows",
    # Phase II Streaming Datasets & Normalization
    "CANONICAL_CHANNELS",
    "ChannelNormalizer",
    "NormalizerStats",
    "extract_raw_channel_matrix",
    "TelemetryWindowDataset",
    "StreamingTelemetryDataset",
    "extract_cell_windows",
    "build_m2_window_cache",
    # Phase II Sequence & State-Space Models
    "DenseRegressionHead",
    "GaussianNLLLoss",
    "TemporalConvNet",
    "BiLSTMAttention",
    "MambaSSM",
    # Phase II Training & Evaluation
    "M2Trainer",
    "TrainingHistory",
    "auto_device",
    "evaluate_sequence_model",
    "get_current_rss_mb",
]

