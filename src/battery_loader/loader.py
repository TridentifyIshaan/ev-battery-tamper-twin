"""Public API: list cells, load one as a canonical DataFrame."""
from __future__ import annotations

import re
from collections.abc import Iterator

import pandas as pd

from .adapters import ADAPTERS
from .registry import DATASETS, DatasetSpec, spec
from .schema import CANONICAL_COLUMNS, CellRef, TrustTier
from .sources import DataSource

_XJTU_RW = re.compile(r"/Batch-5/")


def _cell_id_for(dataset_id: str, path: str) -> str:
    sp = spec(dataset_id)
    if sp.cell_id_re:
        m = re.search(sp.cell_id_re, path)
        if m:
            return m.group(1)
    parts = path.split("/")
    if dataset_id == "ISU_ILCC":
        return parts[-2]
    if dataset_id in {"HUST", "XJTU", "CALB", "ZNion"}:
        return parts[-2]
    if dataset_id in {"Stanford", "NASA_RANDOM"}:
        return parts[-2]
    if dataset_id == "SDU":
        return f"{parts[-2]}/{parts[-1].removesuffix('.parquet')}"
    if dataset_id == "NASA_AGING":
        return parts[-2]
    return parts[-1].removesuffix(".parquet")


def list_cells(src: DataSource, dataset_id: str) -> list[CellRef]:
    """Every cell in one dataset, grouped by cell where files are split."""
    sp = spec(dataset_id)
    paths = src.glob(sp.cell_glob)
    if sp.exclude:
        paths = [p for p in paths if sp.exclude not in p]
    grouped: dict[str, list[str]] = {}
    for p in paths:
        grouped.setdefault(_cell_id_for(dataset_id, p), []).append(p)

    cells = []
    for cell_id, cell_paths in sorted(grouped.items()):
        tier = sp.tier
        # XJTU Batch-5 is random walk: Tier F, not V. See README.md Section 5.
        if dataset_id == "XJTU" and _XJTU_RW.search(cell_paths[0]):
            tier = TrustTier.FIELD
        cells.append(CellRef(
            dataset_id=dataset_id,
            cell_id=cell_id,
            paths=tuple(sorted(cell_paths)),
            meta={"trust_tier": tier},
        ))
    return cells


def load_cell(src: DataSource, cell: CellRef, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read one cell into the canonical schema.

    The frame has CANONICAL_COLUMNS (or a subset if columns is passed);
    channels the lab did not record are all-NaN rather than absent. `df.attrs` carries provenance,
    including the trust tier, so downstream code can refuse to corrupt
    calibration data.
    """
    sp = spec(cell.dataset_id)
    adapter = ADAPTERS[sp.adapter]
    try:
        df = adapter(src, sp, cell.paths, columns=columns)
    except TypeError:
        df = adapter(src, sp, cell.paths)
    df.attrs.update(
        dataset_id=cell.dataset_id,
        cell_id=cell.cell_id,
        trust_tier=cell.meta.get("trust_tier", sp.tier),
        capabilities=sp.capabilities,
        source_paths=cell.paths,
    )
    return df


def iter_cells(src: DataSource, dataset_id: str,
               limit: int | None = None) -> Iterator[tuple[CellRef, pd.DataFrame]]:
    for i, cell in enumerate(list_cells(src, dataset_id)):
        if limit is not None and i >= limit:
            return
        yield cell, load_cell(src, cell)


def assert_attackable(df: pd.DataFrame) -> None:
    """Guard the attack simulator.

    Calibration data must never carry injected faults - if it did, M1 would be
    calibrated on the same corrupted stream it is supposed to independently
    check, and the security result would be circular. This is the enforcement
    point for that rule.
    """
    tier = df.attrs.get("trust_tier")
    if tier is TrustTier.CALIBRATION:
        raise PermissionError(
            f"{df.attrs.get('dataset_id')}/{df.attrs.get('cell_id')} is Tier T "
            "(calibration). Injecting attacks here would make the M4 result "
            "circular. Use a Tier F dataset: CALCE_DYNAMIC, NASA_RANDOM, or "
            "XJTU Batch-5."
        )


__all__ = [
    "DataSource", "CellRef", "TrustTier", "CANONICAL_COLUMNS", "DATASETS",
    "list_cells", "load_cell", "iter_cells", "assert_attackable", "spec",
]
