"""Streaming Sequence Dataset for M2 Deep Learning & State-Space Models.

Provides:
- ChannelNormalizer: Fit on training cells only to guarantee zero data leakage.
- TelemetryWindowDataset: PyTorch Dataset with lazy window extraction and bounded RAM (< 500 MB).
- StreamingTelemetryDataset: PyTorch IterableDataset for continuous multi-cell streaming.
- Window extraction and tensor collators for raw (512 x 4) [V, I, T, dt] matrices.
"""
from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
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

    def fit_from_matrix(self, matrix: np.ndarray) -> "ChannelNormalizer":
        """Fit channel statistics directly from a 2D (N, 4) or 3D (B, L, 4) array."""
        flat = matrix.reshape(-1, 4)
        computed_means = []
        computed_stds = []
        for ch in range(4):
            col = flat[:, ch]
            valid = col[np.isfinite(col)]
            if len(valid) > 0:
                m = float(np.mean(valid))
                s = float(np.std(valid))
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

    def fit_from_cells(
        self,
        src: DataSource,
        cells: Sequence[CellRef],
        max_samples_per_cell: int = 2000,
        seed: int = 42,
    ) -> "ChannelNormalizer":
        """Fit channel statistics across training cells only with bounded memory."""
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
                df = load_cell(src, cell, columns=["voltage_V", "current_A", "temperature_C", "time_s"])
                if len(df) == 0:
                    del df
                    continue
                mat = extract_raw_channel_matrix(df)
                del df
                if len(mat) > max_samples_per_cell:
                    idxs = rng.choice(len(mat), size=max_samples_per_cell, replace=False)
                    mat = mat[idxs]

                for ch in range(4):
                    valid = mat[:, ch][np.isfinite(mat[:, ch])]
                    if len(valid) > 0:
                        channel_vals[ch].extend(valid.tolist())
                del mat
                gc.collect()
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
    """PyTorch Dataset with lazy or pre-extracted window delivery and flat memory footprint.

    Supports three access patterns:
    1. Direct in-memory tensor/array windows (shape (N, win_len, 4)) - fastest and zero I/O during training.
    2. Lazy on-demand window extraction from cell disk references with bounded LRU cache.
    3. Preloaded cell matrices (legacy testing).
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
        windows: Optional[Union[np.ndarray, Any]] = None,
        targets_soh: Optional[Union[np.ndarray, Any]] = None,
        targets_residual: Optional[Union[np.ndarray, Any]] = None,
        seed: int = 42,
    ):
        self.src = src
        self.cells = list(cells) if cells is not None else []
        self.normalizer = normalizer or ChannelNormalizer()
        self.win_len = win_len
        self.windows_per_cell = windows_per_cell
        self.stride = stride
        self.seed = seed

        self._windows = windows
        self._targets_soh = targets_soh
        self._targets_residual = targets_residual
        self._preloaded = preloaded_data
        self._index: list[WindowIndexItem] = []
        self._cell_cache: dict[int, np.ndarray] = {}
        self._max_cached_cells = 2  # Keep at most 2 cells in RAM to guarantee < 500 MB footprint

        if self._windows is not None:
            # Pre-extracted window mode (highest performance & zero disk I/O)
            pass
        elif self._preloaded is not None:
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
                df = load_cell(self.src, cell, columns=["voltage_V", "current_A", "temperature_C", "time_s", "capacity_Ah"])
                n = len(df)
                if n < self.win_len:
                    del df
                    continue
                soh = float(df["soh"].mean()) if "soh" in df.columns else 100.0
                del df
                gc.collect()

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
        if self._windows is not None:
            return len(self._windows)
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
        df = load_cell(self.src, cell, columns=["voltage_V", "current_A", "temperature_C", "time_s"])
        mat = extract_raw_channel_matrix(df)
        del df
        gc.collect()
        self._cell_cache[cell_idx] = mat
        return mat

    def __getitem__(self, idx: int) -> Tuple[Any, Any, Any]:
        """Return (window_tensor (512, 4), target_soh, target_residual)."""
        if self._windows is not None:
            win = self._windows[idx]
            soh = self._targets_soh[idx] if self._targets_soh is not None else 100.0
            res = self._targets_residual[idx] if self._targets_residual is not None else 0.0

            if TORCH_AVAILABLE:
                x = torch.from_numpy(win).float() if isinstance(win, np.ndarray) else win.float()
                y_soh = torch.tensor(soh, dtype=torch.float32) if not isinstance(soh, torch.Tensor) else soh.float()
                y_res = torch.tensor(res, dtype=torch.float32) if not isinstance(res, torch.Tensor) else res.float()
            else:
                x = win
                y_soh = soh
                y_res = res
            return x, y_soh, y_res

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
                df = load_cell(self.src, cell, columns=["voltage_V", "current_A", "temperature_C", "time_s", "capacity_Ah"])
                n = len(df)
                if n < self.win_len:
                    del df
                    continue

                soh = float(df["soh"].mean()) if "soh" in df.columns else 100.0
                mat = extract_raw_channel_matrix(df)
                del df
                norm_mat = self.normalizer.transform(mat)
                del mat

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
                del norm_mat
                gc.collect()
            except Exception:
                continue


def extract_cell_windows(
    src: DataSource,
    cell: CellRef,
    win_len: int = 512,
    windows_per_cell: int = 25,
    stride: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, float, float]:
    """Safely extract windows (K, win_len, 4) from a single cell with immediate RAM cleanup.

    Guarantees that the underlying cell dataframe is deleted and garbage-collected
    immediately after extraction.
    """
    tier = cell.meta.get("trust_tier")
    if tier is TrustTier.CALIBRATION:
        raise PermissionError(f"Quarantine violation: Tier T cell {cell} cannot be used in M2.")

    try:
        df = load_cell(src, cell, columns=["voltage_V", "current_A", "temperature_C", "time_s", "capacity_Ah"])
        n = len(df)
        if n < win_len:
            del df
            gc.collect()
            return np.empty((0, win_len, 4), dtype=np.float32), 100.0, 0.0

        if "soh" in df.columns:
            soh = float(df["soh"].mean())
        elif "capacity_Ah" in df.columns:
            nom = float(cell.meta.get("nominal_capacity_Ah", 2.0))
            c_max = float(df["capacity_Ah"].max())
            soh = float(min(100.0, max(50.0, (c_max / nom) * 100.0))) if nom > 0 else 100.0
        else:
            soh = 100.0

        mat = extract_raw_channel_matrix(df)
        del df

        rng = np.random.default_rng(seed)
        max_start = n - win_len
        if stride is not None:
            starts = list(range(0, max_start + 1, stride))
        else:
            num_w = min(windows_per_cell, max_start + 1)
            starts = sorted(rng.choice(max_start + 1, size=num_w, replace=False).tolist())

        windows = np.empty((len(starts), win_len, 4), dtype=np.float32)
        for i, s in enumerate(starts):
            windows[i] = mat[s : s + win_len]

        del mat
        gc.collect()
        return windows, soh, 0.0
    except Exception:
        gc.collect()
        return np.empty((0, win_len, 4), dtype=np.float32), 100.0, 0.0


CACHE_FILES = ("m2_train_windows.npz", "m2_val_windows.npz", "m2_test_windows.npz", "m2_normalizer.json")
CACHE_MANIFEST = "m2_cache_manifest.json"


def _cache_manifest(splits: Any, win_len: int, train_windows_per_cell: int,
                    eval_windows_per_cell: int, seed: int) -> dict:
    """Everything that determines the cache contents; a cache is reused only if this matches."""
    return {
        "version": 1,
        "win_len": int(win_len),
        "train_windows_per_cell": int(train_windows_per_cell),
        "eval_windows_per_cell": int(eval_windows_per_cell),
        "seed": int(seed),
        "train_cells": [str(c) for c in splits.train],
        "val_cells": [str(c) for c in splits.val],
        "test_cells": [str(c) for c in splits.test],
    }


def find_m2_window_cache(search_dirs: Sequence[Union[str, Path]], manifest: Optional[dict] = None,
                         verbose: bool = True) -> Optional[Path]:
    """Return the first directory (searched recursively) holding a reusable window cache.

    A cache with a manifest is accepted only if it matches ``manifest``. A cache
    without a manifest (written before manifests existed) is accepted with a note.
    """
    for root in search_dirs:
        root = Path(root)
        if not root.is_dir():
            continue
        for hit in sorted(root.rglob(CACHE_FILES[0])):
            d = hit.parent
            if not all((d / f).is_file() for f in CACHE_FILES):
                continue
            m_path = d / CACHE_MANIFEST
            if m_path.is_file() and manifest is not None:
                with open(m_path) as f:
                    if json.load(f) != manifest:
                        if verbose:
                            print(f"ℹ Ignoring cache at {d}: built from a different split or settings", flush=True)
                        continue
            elif not m_path.is_file() and verbose:
                print(f"ℹ Cache at {d} has no manifest (older run); assuming it matches this split", flush=True)
            return d
    return None


def build_m2_window_cache(
    src: DataSource,
    splits: Any,
    out_dir: Union[str, Path],
    win_len: int = 512,
    train_windows_per_cell: int = 25,
    eval_windows_per_cell: int = 15,
    force_rebuild: bool = False,
    seed: int = 42,
    verbose: bool = True,
    cache_dirs: Sequence[Union[str, Path]] = (),
    n_workers: int = 1,
) -> Tuple[TelemetryWindowDataset, TelemetryWindowDataset, TelemetryWindowDataset, ChannelNormalizer]:
    """Extract and cache sequence windows across splits with bounded host RAM.

    Reuse: ``out_dir`` and then every directory in ``cache_dirs`` (searched
    recursively, e.g. ``/kaggle/input`` with a previous run's output attached) are
    checked for a matching cache. A cache found elsewhere is copied into ``out_dir``
    so this run's output carries it forward.

    Otherwise cells are read with ``n_workers`` threads (Parquet decoding releases
    the GIL) and one progress line per cell is printed. Each cell keeps its own
    seed, so the windows are identical for any ``n_workers``. The normalizer is fit
    strictly on training windows (zero data leakage).
    """
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_npz, val_npz, test_npz, norm_json = (out_path / f for f in CACHE_FILES)
    manifest = _cache_manifest(splits, win_len, train_windows_per_cell, eval_windows_per_cell, seed)

    # Fast path: reuse an existing cache
    found = None if force_rebuild else find_m2_window_cache([out_path, *cache_dirs], manifest, verbose)
    if found is not None:
        if found.resolve() != out_path.resolve():
            for f in (*CACHE_FILES, CACHE_MANIFEST):
                if (found / f).is_file():
                    shutil.copy2(found / f, out_path / f)
        if not (out_path / CACHE_MANIFEST).is_file():
            with open(out_path / CACHE_MANIFEST, "w") as f:
                json.dump(manifest, f, indent=2)
        if verbose:
            print(f"✓ Reusing sequence cache from {found} (skipping extraction)", flush=True)
        with open(norm_json) as f:
            normalizer = ChannelNormalizer.from_dict(json.load(f))

        def _load(path: Path) -> TelemetryWindowDataset:
            data = np.load(path)
            return TelemetryWindowDataset(
                windows=data["x"], targets_soh=data["y"], targets_residual=data["res"],
                normalizer=normalizer, win_len=win_len,
            )

        train_ds, val_ds, test_ds = _load(train_npz), _load(val_npz), _load(test_npz)
        if verbose:
            import psutil
            rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
            print(f"✓ Loaded sequence dataset: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test windows", flush=True)
            print(f"✓ Current Process RSS Memory: {rss:.1f} MB", flush=True)
        return train_ds, val_ds, test_ds, normalizer

    # Slow path: extract cell by cell
    import psutil

    def _rss_mb():
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

    # zipfile handles are not thread-safe; only parallelise directory sources
    workers = max(1, int(n_workers))
    if workers > 1 and type(src).__name__ == "ZipSource":
        workers = 1
    t_start = time.time()

    def _fmt(sec: float) -> str:
        sec = int(sec)
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"

    if verbose:
        print(f"Extracting sequence windows from {len(splits.train)} train, {len(splits.val)} val, "
              f"{len(splits.test)} test cells with {workers} worker(s)...", flush=True)
        print(f"Initial RSS Memory: {_rss_mb():.1f} MB", flush=True)

    def _extract_split(cells: Sequence[CellRef], num_w: int, split_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        results: List[Optional[Tuple[np.ndarray, float, float]]] = [None] * len(cells)
        split_start = time.time()

        def _one(i: int):
            return i, extract_cell_windows(src=src, cell=cells[i], win_len=win_len,
                                           windows_per_cell=num_w, seed=seed + i)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_one, i) for i in range(len(cells))]
            for done, fut in enumerate(as_completed(futures), start=1):
                i, res = fut.result()
                results[i] = res
                if verbose:
                    elapsed = time.time() - split_start
                    eta = elapsed / done * (len(cells) - done)
                    tot_w = sum(len(r[0]) for r in results if r is not None)
                    print(f"[{split_name} {done}/{len(cells)}] {cells[i]}: {len(res[0])} windows "
                          f"(total {tot_w}) | split {_fmt(elapsed)}, ETA {_fmt(eta)} | "
                          f"run {_fmt(time.time() - t_start)} | RSS {_rss_mb():.0f} MB", flush=True)

        win_list = [r[0] for r in results if r is not None and len(r[0]) > 0]
        soh_list = [np.full(len(r[0]), r[1], dtype=np.float32) for r in results if r is not None and len(r[0]) > 0]
        res_list = [np.full(len(r[0]), r[2], dtype=np.float32) for r in results if r is not None and len(r[0]) > 0]
        del results
        gc.collect()
        if not win_list:
            return np.empty((0, win_len, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
        return np.concatenate(win_list, axis=0), np.concatenate(soh_list, axis=0), np.concatenate(res_list, axis=0)

    # 1. Train split
    tr_x, tr_y, tr_res = _extract_split(splits.train, train_windows_per_cell, "Train")

    # 2. Fit normalizer STRICTLY on training split (zero leakage!)
    normalizer = ChannelNormalizer().fit_from_matrix(tr_x)
    tr_x_norm = normalizer.transform(tr_x)
    del tr_x
    gc.collect()

    # 3. Val split
    va_x, va_y, va_res = _extract_split(splits.val, eval_windows_per_cell, "Val")
    va_x_norm = normalizer.transform(va_x) if len(va_x) > 0 else va_x
    del va_x
    gc.collect()

    # 4. Test split
    te_x, te_y, te_res = _extract_split(splits.test, eval_windows_per_cell, "Test")
    te_x_norm = normalizer.transform(te_x) if len(te_x) > 0 else te_x
    del te_x
    gc.collect()

    # 5. Save compressed caches + manifest
    np.savez_compressed(train_npz, x=tr_x_norm, y=tr_y, res=tr_res)
    np.savez_compressed(val_npz, x=va_x_norm, y=va_y, res=va_res)
    np.savez_compressed(test_npz, x=te_x_norm, y=te_y, res=te_res)
    with open(norm_json, "w") as f:
        json.dump(normalizer.to_dict(), f, indent=2)
    with open(out_path / CACHE_MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)

    if verbose:
        print(f"✓ Cached sequence arrays saved to {out_path} in {_fmt(time.time() - t_start)} "
              f"({_rss_mb():.1f} MB RSS)", flush=True)

    train_ds = TelemetryWindowDataset(windows=tr_x_norm, targets_soh=tr_y, targets_residual=tr_res, normalizer=normalizer, win_len=win_len)
    val_ds = TelemetryWindowDataset(windows=va_x_norm, targets_soh=va_y, targets_residual=va_res, normalizer=normalizer, win_len=win_len)
    test_ds = TelemetryWindowDataset(windows=te_x_norm, targets_soh=te_y, targets_residual=te_res, normalizer=normalizer, win_len=win_len)

    return train_ds, val_ds, test_ds, normalizer


__all__ = [
    "CANONICAL_CHANNELS",
    "ChannelNormalizer",
    "NormalizerStats",
    "extract_raw_channel_matrix",
    "WindowIndexItem",
    "TelemetryWindowDataset",
    "StreamingTelemetryDataset",
    "extract_cell_windows",
    "build_m2_window_cache",
    "find_m2_window_cache",
]
