"""Unit tests for M2 model splitting and evaluation utilities."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_loader.models_m2 import (
    evaluate_regression_metrics,
    extract_window_tabular_features,
    make_cell_splits,
)
from battery_loader.schema import CellRef, TrustTier


def test_splitting_respects_farasis_groups():
    # Farasis sibling cells sharing group prefix
    cells = [
        CellRef("Farasis", "1_1_a", meta={"trust_tier": TrustTier.VALIDATION}),
        CellRef("Farasis", "1_1_b", meta={"trust_tier": TrustTier.VALIDATION}),
        CellRef("Farasis", "2_1_a", meta={"trust_tier": TrustTier.VALIDATION}),
        CellRef("Farasis", "2_1_b", meta={"trust_tier": TrustTier.VALIDATION}),
        CellRef("Farasis", "3_1_a", meta={"trust_tier": TrustTier.VALIDATION}),
        CellRef("Farasis", "3_1_b", meta={"trust_tier": TrustTier.VALIDATION}),
    ]
    splits = make_cell_splits(cells, train_frac=0.6, val_frac=0.2, test_frac=0.2, seed=42)

    train_ids = {c.cell_id for c in splits.train}
    val_ids = {c.cell_id for c in splits.val}
    test_ids = {c.cell_id for c in splits.test}

    # Sibling pairs must never be split across sets
    for pair in [("1_1_a", "1_1_b"), ("2_1_a", "2_1_b"), ("3_1_a", "3_1_b")]:
        in_train = pair[0] in train_ids and pair[1] in train_ids
        in_val = pair[0] in val_ids and pair[1] in val_ids
        in_test = pair[0] in test_ids and pair[1] in test_ids
        assert in_train or in_val or in_test, f"Group sibling pair {pair} was split!"
    print("✓ test_splitting_respects_farasis_groups passed")


def test_splitting_respects_sdu_life_phases():
    cells = [
        CellRef("SDU", "Primary_use_phase/1", meta={"trust_tier": TrustTier.CONTROL}),
        CellRef("SDU", "Second_life_phase/1", meta={"trust_tier": TrustTier.CONTROL}),
        CellRef("SDU", "Primary_use_phase/2", meta={"trust_tier": TrustTier.CONTROL}),
        CellRef("SDU", "Second_life_phase/2", meta={"trust_tier": TrustTier.CONTROL}),
    ]
    splits = make_cell_splits(cells, train_frac=0.5, val_frac=0.25, test_frac=0.25, seed=1)

    train_ids = {c.cell_id for c in splits.train}
    val_ids = {c.cell_id for c in splits.val}
    test_ids = {c.cell_id for c in splits.test}

    for num in ("1", "2"):
        p = f"Primary_use_phase/{num}"
        s = f"Second_life_phase/{num}"
        in_train = p in train_ids and s in train_ids
        in_val = p in val_ids and s in val_ids
        in_test = p in test_ids and s in test_ids
        assert in_train or in_val or in_test, f"SDU cell {num} phases were split!"
    print("✓ test_splitting_respects_sdu_life_phases passed")


def test_tier_t_quarantine_in_splitting():
    cells = [
        CellRef("CALCE_OCV", "c1", meta={"trust_tier": TrustTier.CALIBRATION}),
        CellRef("Stanford", "s1", meta={"trust_tier": TrustTier.VALIDATION}),
    ]
    try:
        make_cell_splits(cells)
        assert False, "Expected PermissionError for Tier T cell in split"
    except PermissionError as e:
        assert "Quarantine violation" in str(e)
    print("✓ test_tier_t_quarantine_in_splitting passed")


def test_window_tabular_feature_extraction():
    df = pd.DataFrame({
        "time_s": np.arange(100, dtype="float64"),
        "voltage_V": 3.7 + 0.1 * np.sin(np.linspace(0, 3.14, 100)),
        "current_A": np.full(100, 2.0),
        "temperature_C": np.linspace(25.0, 28.0, 100),
    })
    feat = extract_window_tabular_features(df)
    assert "voltage_V_mean" in feat
    assert "current_A_peak" not in feat or "current_A_max" in feat
    assert 3.6 < feat["voltage_V_mean"] < 3.9
    assert feat["temperature_C_span"] == 3.0
    print("✓ test_window_tabular_feature_extraction passed")


def test_regression_metrics():
    y_true = np.array([100.0, 95.0, 90.0, 85.0])
    y_pred = np.array([99.0, 95.5, 89.0, 86.0])
    m = evaluate_regression_metrics(y_true, y_pred)

    assert m["mae"] == 0.875
    assert m["rmse"] == 0.9014
    assert m["r2"] > 0.95
    print("✓ test_regression_metrics passed")


if __name__ == "__main__":
    test_splitting_respects_farasis_groups()
    test_splitting_respects_sdu_life_phases()
    test_tier_t_quarantine_in_splitting()
    test_window_tabular_feature_extraction()
    test_regression_metrics()
    print("\nAll M2 model tests passed successfully!")
