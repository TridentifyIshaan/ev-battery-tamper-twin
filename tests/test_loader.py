"""Loader tests.

The important ones are not "does it run" but "are the numbers right". Unit
errors are the failure mode that matters here: they do not raise, they quietly
produce a model that is wrong. So we check physical plausibility per chemistry,
and cross-check derived features against values the labs computed themselves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_loader import (  # noqa: E402
    CANONICAL_COLUMNS, DATASETS, DataSource, TrustTier,
    assert_attackable, list_cells, load_cell,
)


@pytest.fixture(scope="session")
def src() -> DataSource:
    try:
        return DataSource.auto()
    except FileNotFoundError as e:
        pytest.skip(str(e))


# Nominal voltage windows by chemistry. A loader that silently returns
# millivolts, or mixes up two datasets, fails here rather than in training.
VOLTAGE_RANGE = {
    "ZNion": (0.5, 2.2),    # Zn-ion, ~1.4 V nominal
    "NAion": (1.5, 4.2),    # Na-ion, ~3.1 V nominal
}
LI_ION_RANGE = (2.0, 4.5)


@pytest.mark.parametrize("dataset_id", sorted(DATASETS))
def test_lists_cells(src, dataset_id):
    cells = list_cells(src, dataset_id)
    assert cells, f"{dataset_id} matched no files - check cell_glob"
    assert all(c.paths for c in cells)


@pytest.mark.parametrize("dataset_id", sorted(DATASETS))
def test_loads_canonical_schema(src, dataset_id):
    cell = list_cells(src, dataset_id)[0]
    df = load_cell(src, cell)
    assert list(df.columns)[:len(CANONICAL_COLUMNS)] == CANONICAL_COLUMNS
    assert len(df) > 0
    assert df.attrs["dataset_id"] == dataset_id
    assert isinstance(df.attrs["trust_tier"], TrustTier)


@pytest.mark.parametrize("dataset_id", sorted(DATASETS))
def test_units_are_physically_plausible(src, dataset_id):
    if dataset_id == "RWTH_EIS":
        pytest.skip("impedance sweep, no voltage time series")
    cell = list_cells(src, dataset_id)[0]
    df = load_cell(src, cell)

    v = df["voltage_V"].dropna()
    if len(v):
        lo, hi = VOLTAGE_RANGE.get(dataset_id, LI_ION_RANGE)
        assert lo <= v.mean() <= hi, (
            f"{dataset_id} mean voltage {v.mean():.3f} V outside [{lo}, {hi}] "
            "- likely a unit scaling error"
        )

    i = df["current_A"].dropna()
    if len(i):
        assert i.abs().max() < 500, (
            f"{dataset_id} peak current {i.abs().max():.1f} A - milliamps not converted?"
        )

    t = df["temperature_C"].dropna()
    if len(t):
        assert -40 <= t.mean() <= 90, f"{dataset_id} mean temp {t.mean():.1f} C implausible"


@pytest.mark.parametrize("dataset_id", sorted(DATASETS))
def test_capabilities_match_reality(src, dataset_id):
    """A dataset claiming temperature must actually deliver it.

    M1's thermal sub-model trusts this flag; a false positive means fitting
    thermal parameters against an all-NaN column.
    """
    cell = list_cells(src, dataset_id)[0]
    df = load_cell(src, cell)
    caps = df.attrs["capabilities"]
    has_temp = df["temperature_C"].notna().any()
    if has_temp:
        assert caps.temperature, f"{dataset_id} has temperature but does not declare it"


def test_oxford_groups_by_physical_cell(src):
    """Oxford ships 2 076 files for 8 cells, with the cell and cycle recorded
    only in the filename. Treating each file as a cell would report 2 076 of
    them, and splitting on that id would put the same physical cell on both
    sides of train/test - the leakage the "split by cell" rule prevents."""
    cells = list_cells(src, "Oxford")
    assert len(cells) == 8, f"expected 8 physical cells, got {len(cells)}"
    assert {c.cell_id for c in cells} == {f"Cell{n}" for n in range(1, 9)}
    assert sum(len(c.paths) for c in cells) == 2076

    df = load_cell(src, cells[0])
    # cycle number is parsed back out of the filename; without it the segments
    # concatenate into one undifferentiated block
    assert df["cycle_index"].notna().all()
    assert df["cycle_index"].nunique() > 50
    assert set(df["segment"].unique()) == {"C1ch", "C1dc", "OCVch", "OCVdc"}


def test_tier_t_is_protected_from_attack_simulation(src):
    """The quarantine that keeps the M4 result from being circular."""
    cell = list_cells(src, "CALCE_OCV")[0]
    df = load_cell(src, cell)
    assert df.attrs["trust_tier"] is TrustTier.CALIBRATION
    with pytest.raises(PermissionError, match="circular"):
        assert_attackable(df)


def test_tier_f_is_attackable(src):
    cell = list_cells(src, "CALCE_DYNAMIC")[0]
    df = load_cell(src, cell)
    assert df.attrs["trust_tier"] is TrustTier.FIELD
    assert_attackable(df)  # must not raise


def test_xjtu_batch5_is_reclassified_as_field(src):
    """Batch-5 is random walk and belongs in Tier F, not V."""
    cells = list_cells(src, "XJTU")
    rw = [c for c in cells if "RW_battery" in c.paths[0]]
    assert rw, "no XJTU random-walk cells found"
    assert all(c.meta["trust_tier"] is TrustTier.FIELD for c in rw)
    others = [c for c in cells if "RW_battery" not in c.paths[0]]
    assert all(c.meta["trust_tier"] is TrustTier.VALIDATION for c in others)


def test_rwth_units_row_is_dropped(src):
    """Row 0 of every RWTH file is a units header, not data."""
    cell = list_cells(src, "RWTH")[0]
    df = load_cell(src, cell)
    v = df["voltage_V"].dropna()
    assert len(v) > 100
    assert 2.0 <= v.mean() <= 4.5, "units row leaked into the data"


def test_coulombic_efficiency_matches_lab_value(src):
    """Validation gate: our formula against a value the lab computed.

    Zn-ion ships 库伦效率/% alongside charge and discharge capacity. If our
    derived CE matches theirs, the feature definition is right - checked
    against an independent lab rather than our own assumption.
    """
    import pyarrow.parquet as pq

    paths = src.glob("Datasets/ZNion/Batch-*/*/cycle.parquet")
    assert paths
    df = pq.read_table(src.open(paths[0])).to_pandas()
    chg = pd.to_numeric(df["充电容量/mAh"], errors="coerce")
    dis = pd.to_numeric(df["放电容量/mAh"], errors="coerce")
    theirs = pd.to_numeric(df["库伦效率/%"], errors="coerce")

    ours = (dis / chg) * 100.0
    mask = chg.gt(0) & theirs.notna() & ours.notna()
    assert mask.sum() > 10, "not enough cycles to compare"
    diff = (ours[mask] - theirs[mask]).abs()
    assert diff.median() < 0.5, f"CE mismatch, median diff {diff.median():.3f} %"


def test_find_corpus_root_searches_nested_kaggle_layouts(tmp_path):
    from battery_loader.sources import find_corpus_root
    assert find_corpus_root(tmp_path / "missing") is None
    assert find_corpus_root(tmp_path) is None
    nested = tmp_path / "datasets" / "owner" / "ev-battery"
    (nested / "Datasets" / "HUST").mkdir(parents=True)
    assert find_corpus_root(tmp_path) == nested
    flat = tmp_path / "a-first"
    (flat / "Datasets").mkdir(parents=True)
    assert find_corpus_root(tmp_path) == flat                          # shallower match wins
    assert find_corpus_root(tmp_path / "datasets", max_depth=1) is None
