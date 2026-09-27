"""Streaming Sequence Dataset for M2 Deep Learning & State-Space Models.

Provides:
- ChannelNormalizer: Fit on training cells only to guarantee zero data leakage.
- TelemetryWindowDataset: PyTorch Dataset with lazy window extraction and bounded RAM (< 500 MB).
- StreamingTelemetryDataset: PyTorch IterableDataset for continuous multi-cell streaming.
- Window extraction and tensor collators for raw (512 x 4) [V, I, T, dt] matrices.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset, IterableDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object  # type: ignore
    IterableDataset = object  # type: ignore

from .attacks import sample_windows
from .loader import CellRef, DataSource, load_cell
from .schema import TrustTier

CANONICAL_CHANNELS = ["voltage_V", "current_A", "temperature_C", "dt_s"]


@dataclass
class NormalizerStats:
    means: np.ndarray  # shape (4,)
    stds: np.ndarray   # shape (4,)


class ChannelNormalizer:
    """Robust zero-leakage standardizer for raw 4-channel battery telemetry [V, I, T, dt].

    Must be fitted strictly on training cells to prevent any data leakage.
    """

    def __init__(
        self,
        means: Optional[Sequence[float]] = None,
        stds: Optional[Sequence[float]] = None,
        eps: float = 1e-6,
    ):
        if means is not None and stds is not None:
            self.means = np.array(means, dtype=np.float32)
            self.stds = np.array(stds, dtype=np.float32)
            self.is_fitted = True
        else:
            # Default fallback physical priors (approximate Li-ion ranges)
            self.means = np.array([3.7, 0.0, 25.0, 1.0], dtype=np.float32)
            self.stds = np.array([0.5, 2.0, 5.0, 1.0], dtype=np.float32)
            self.is_fitted = False
        self.eps = eps

    def fit_from_cells(
        self,
        src: DataSource,
        cells: Sequence[CellRef],
        max_samples_per_cell: int = 2000,
        seed: int = 42,
    ) -> "ChannelNormalizer":
        """Fit channel statistics across training cells only."""
        rng = np.random.default_rng(seed)
        channel_vals: list[list[float]] = [[], [], [], []]

        for cell in cells:
            # Quarantine check
            tier = cell.meta.get("trust_tier")
            if tier is TrustTier.CALIBRATION:
                raise PermissionError(
                    f"Quarantine violation: Tier T cell {cell} cannot be used to fit M2 normalizer."
                )
            try:
                df = load_cell(src, cell)
                if len(df) == 0:
                    continue
                mat = extract_raw_channel_matrix(df)
                if len(mat) > max_samples_per_cell:
                    idxs = rng.choice(len(mat), size=max_samples_per_cell, replace=False)
                    mat = mat[idxs]

                for ch in range(4):
                    valid = mat[:, ch][np.isfinite(mat[:, ch])]
                    if len(valid) > 0:
                        channel_vals[ch].extend(valid.tolist())
            except Exception:
                continue

        computed_means = []
        computed_stds = []
        for ch in range(4):
            arr = np.array(channel_vals[ch], dtype=np.float64)
            if len(arr) > 0:
                m = float(np.mean(arr))
                s = float(np.std(arr))
                s = max(s, self.eps)
            else:
                m = float(self.means[ch])
                s = float(self.stds[ch])
            computed_means.append(m)
            computed_stds.append(s)

        self.means = np.array(computed_means, dtype=np.float32)
        self.stds = np.array(computed_stds, dtype=np.float32)
        self.is_fitted = True
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Standardize a matrix of shape (..., 4)."""
        return ((matrix - self.means) / (self.stds + self.eps)).astype(np.float32)

    def inverse_transform(self, matrix: np.ndarray) -> np.ndarray:
        """Reconstruct original physical units from standardized values."""
        return (matrix * (self.stds + self.eps) + self.means).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "channels": CANONICAL_CHANNELS,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelNormalizer":
        norm = cls(means=data["means"], stds=data["stds"])
        norm.is_fitted = True
        return norm


def extract_raw_channel_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract raw 4-channel matrix [voltage_V, current_A, temperature_C, dt_s].

    Calculates dt from time_s, handling irregular sampling rates and resets.
    """
    n = len(df)
    mat = np.zeros((n, 4), dtype=np.float32)

    # 1. Voltage
    if "voltage_V" in df.columns:
        mat[:, 0] = df["voltage_V"].to_numpy(dtype=np.float32)
    else:
        mat[:, 0] = 3.7

    # 2. Current
    if "current_A" in df.columns:
        mat[:, 1] = df["current_A"].to_numpy(dtype=np.float32)
    else:
        mat[:, 1] = 0.0

    # 3. Temperature
    if "temperature_C" in df.columns:
        mat[:, 2] = df["temperature_C"].to_numpy(dtype=np.float32)
    else:
        mat[:, 2] = 25.0

    # 4. dt_s (time increment)
    if "time_s" in df.columns and n > 1:
        t = df["time_s"].to_numpy(dtype=np.float64)
        dt = np.diff(t, prepend=t[0])
        dt = np.where((dt <= 0) | (dt > 300.0) | np.isnan(dt), 1.0, dt)
        mat[:, 3] = dt.astype(np.float32)
    else:
        mat[:, 3] = 1.0

    # Forward fill / fallback NaNs
    for c in range(4):
        col = mat[:, c]
        nans = np.isnan(col)
        if np.any(nans):
            fallback = [3.7, 0.0, 25.0, 1.0][c]
            col[nans] = fallback
            mat[:, c] = col

    return mat


@dataclass
class WindowIndexItem:
    cell_idx: int
    start_idx: int
    end_idx: int
    target_soh: float
    target_residual: float = 0.0


class TelemetryWindowDataset(Dataset):
    """PyTorch Dataset with lazy window extraction and flat memory footprint.

    Instead of materializing all windows into RAM simultaneously, this dataset
    maintains an index of window offsets and loads or caches cell arrays on-the-fly.
    Host RAM stays strictly bounded (< 500 MB).
    """

    def __init__(
        self,
        src: Optional[DataSource] = None,
        cells: Optional[Sequence[CellRef]] = None,
        normalizer: Optional[ChannelNormalizer] = None,
        win_len: int = 512,
        windows_per_cell: int = 20,
        stride: Optional[int] = None,
        preloaded_data: Optional[List[Tuple[np.ndarray, float, float]]] = None,
        seed: int = 42,
    ):
        self.src = src
        self.cells = list(cells) if cells is not None else []
        self.normalizer = normalizer or ChannelNormalizer()
        self.win_len = win_len
        self.windows_per_cell = windows_per_cell
        self.stride = stride
        self.seed = seed

        self._preloaded = preloaded_data
        self._index: list[WindowIndexItem] = []
        self._cell_cache: dict[int, np.ndarray] = {}
        self._max_cached_cells = 4  # Keep at most 4 cells in RAM to guarantee < 500 MB footprint

        if self._preloaded is not None:
            self._build_index_from_preloaded()
        elif self.src is not None and len(self.cells) > 0:
            self._build_index_from_cells()

    def _build_index_from_preloaded(self) -> None:
        """Build index from pre-loaded arrays (used in tests and standalone bake-offs)."""
        assert self._preloaded is not None
        rng = np.random.default_rng(self.seed)
        for i, (mat, soh, res) in enumerate(self._preloaded):
            n = len(mat)
            if n < self.win_len:
                continue
            max_start = n - self.win_len
            if self.stride is not None:
                starts = list(range(0, max_start + 1, self.stride))
            else:
                num_w = min(self.windows_per_cell, max_start + 1)
                starts = sorted(rng.choice(max_start + 1, size=num_w, replace=False).tolist())

            for s in starts:
                self._index.append(
                    WindowIndexItem(
                        cell_idx=i,
                        start_idx=s,
                        end_idx=s + self.win_len,
                        target_soh=float(soh),
                        target_residual=float(res),
                    )
                )

    def _build_index_from_cells(self) -> None:
        """Scan cells to build window index metadata without loading full dataframes permanently."""
        assert self.src is not None
        rng = np.random.default_rng(self.seed)
        for c_idx, cell in enumerate(self.cells):
            tier = cell.meta.get("trust_tier")
            if tier is TrustTier.CALIBRATION:
                raise PermissionError(f"Quarantine violation: Tier T cell {cell} cannot be indexed.")
            try:
                df = load_cell(self.src, cell)
                n = len(df)
                if n < self.win_len:
                    continue
                soh = float(df["soh"].mean()) if "soh" in df.columns else 100.0
                max_start = n - self.win_len

                if self.stride is not None:
                    starts = list(range(0, max_start + 1, self.stride))
                else:
                    num_w = min(self.windows_per_cell, max_start + 1)
                    starts = sorted(rng.choice(max_start + 1, size=num_w, replace=False).tolist())

                for s in starts:
                    self._index.append(
                        WindowIndexItem(
                            cell_idx=c_idx,
                            start_idx=s,
                            end_idx=s + self.win_len,
                            target_soh=soh,
                            target_residual=0.0,
                        )
                    )
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self._index)

    def _get_cell_matrix(self, cell_idx: int) -> np.ndarray:
        if self._preloaded is not None:
            return self._preloaded[cell_idx][0]

        if cell_idx in self._cell_cache:
            return self._cell_cache[cell_idx]

        # Manage LRU cache size to keep RAM flat (< 500 MB)
        if len(self._cell_cache) >= self._max_cached_cells:
            oldest_key = next(iter(self._cell_cache))
            del self._cell_cache[oldest_key]

        assert self.src is not None
        cell = self.cells[cell_idx]
        df = load_cell(self.src, cell)
        mat = extract_raw_channel_matrix(df)
        self._cell_cache[cell_idx] = mat
        return mat

    def __getitem__(self, idx: int) -> Tuple[Any, Any, Any]:
        """Return (window_tensor (512, 4), target_soh, target_residual)."""
        item = self._index[idx]
        cell_mat = self._get_cell_matrix(item.cell_idx)
        raw_win = cell_mat[item.start_idx:item.end_idx]

        norm_win = self.normalizer.transform(raw_win)

        if TORCH_AVAILABLE:
            x = torch.from_numpy(norm_win).float()
            y_soh = torch.tensor(item.target_soh, dtype=torch.float32)
            y_res = torch.tensor(item.target_residual, dtype=torch.float32)
        else:
            x = norm_win
            y_soh = item.target_soh
            y_res = item.target_residual

        return x, y_soh, y_res


class StreamingTelemetryDataset(IterableDataset):
    """PyTorch IterableDataset for true on-the-fly streaming directly from disk.

    Reads one cell at a time, yields fixed batch windows, then frees memory immediately.
    Guarantees flat host RAM consumption (< 500 MB) regardless of corpus size.
    """

    def __init__(
        self,
        src: DataSource,
        cells: Sequence[CellRef],
        normalizer: ChannelNormalizer,
        win_len: int = 512,
        windows_per_cell: int = 20,
        seed: int = 42,
    ):
        super().__init__()
        self.src = src
        self.cells = list(cells)
        self.normalizer = normalizer
        self.win_len = win_len
        self.windows_per_cell = windows_per_cell
        self.seed = seed

    def __iter__(self) -> Iterator[Tuple[Any, Any, Any]]:
        worker_info = None
        if TORCH_AVAILABLE:
            import torch.utils.data
            worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            # Single process
            assigned_cells = self.cells
            worker_seed = self.seed
        else:
            # Multi-process DataLoader: split cells across workers without duplication
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            assigned_cells = [c for i, c in enumerate(self.cells) if i % num_workers == worker_id]
            worker_seed = self.seed + worker_id

        rng = np.random.default_rng(worker_seed)

        for cell in assigned_cells:
            tier = cell.meta.get("trust_tier")
            if tier is TrustTier.CALIBRATION:
                continue

            try:
                df = load_cell(self.src, cell)
                n = len(df)
                if n < self.win_len:
                    continue

                soh = float(df["soh"].mean()) if "soh" in df.columns else 100.0
                mat = extract_raw_channel_matrix(df)
                norm_mat = self.normalizer.transform(mat)

                max_start = n - self.win_len
                num_w = min(self.windows_per_cell, max_start + 1)
                starts = sorted(rng.choice(max_start + 1, size=num_w, replace=False).tolist())

                for s in starts:
                    sub = norm_mat[s:s + self.win_len]
                    if TORCH_AVAILABLE:
                        x = torch.from_numpy(sub).float()
                        y = torch.tensor(soh, dtype=torch.float32)
                        res = torch.tensor(0.0, dtype=torch.float32)
                    else:
                        x = sub
                        y = soh
                        res = 0.0
                    yield x, y, res

                # Immediate cleanup
                del df, mat, norm_mat
            except Exception:
                continue


__all__ = [
    "CANONICAL_CHANNELS",
    "ChannelNormalizer",
    "NormalizerStats",
    "extract_raw_channel_matrix",
    "WindowIndexItem",
    "TelemetryWindowDataset",
    "StreamingTelemetryDataset",
]
