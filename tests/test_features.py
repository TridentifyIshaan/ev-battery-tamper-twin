"""Unit tests for feature engineering pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_loader.features import (
    compute_dq_dv,
    compute_energy_throughput,
    compute_gradients,
    compute_internal_resistance,
    compute_soc,
    compute_soh_and_fade,
    extract_features,
)


def sample_synthetic_telemetry(n: int = 1000) -> pd.DataFrame:
    t = np.arange(n, dtype="float64")
    # Alternating charge/discharge steps
    i = np.where((t // 100) % 2 == 0, 2.0, -2.0)
    v = 3.7 + 0.05 * i - 0.0001 * t
    temp = 25.0 + 0.01 * t
    cap = 2.0 - 0.0005 * t
    cyc = (t // 200).astype("float64")

    return pd.DataFrame({
        "time_s": t,
        "voltage_V": v,
        "current_A": i,
        "temperature_C": temp,
        "capacity_Ah": cap,
        "cycle_index": cyc,
    })


def test_soc_bounds_and_integration():
    df = sample_synthetic_telemetry(500)
    soc = compute_soc(df, q_nominal_ah=2.0)
    assert len(soc) == len(df)
    assert (soc >= 0.0).all() and (soc <= 1.0).all()
    assert soc.iloc[0] == 1.0
    print("✓ test_soc_bounds_and_integration passed")


def test_soh_and_capacity_fade():
    df = sample_synthetic_telemetry(1000)
    soh, fade = compute_soh_and_fade(df)
    assert len(soh) == len(df)
    assert len(fade) == len(df)
    assert (soh > 50.0).all() and (soh <= 150.0).all()
    assert (fade >= 0.0).all() and (fade <= 1.0).all()
    print("✓ test_soh_and_capacity_fade passed")


def test_internal_resistance_step():
    df = sample_synthetic_telemetry(500)
    r = compute_internal_resistance(df)
    assert len(r) == len(df)
    assert not r.isna().any()
    assert 0.001 <= r.median() <= 0.5
    print("✓ test_internal_resistance_step passed")


def test_gradients():
    df = sample_synthetic_telemetry(200)
    dt_dt, dv_dt = compute_gradients(df)
    assert len(dt_dt) == len(df)
    assert len(dv_dt) == len(df)
    assert not dt_dt.isna().any()
    assert not dv_dt.isna().any()
    assert abs(dt_dt.mean() - 0.01) < 0.005
    print("✓ test_gradients passed")


def test_energy_throughput():
    df = sample_synthetic_telemetry(3600)  # 1 hour
    energy = compute_energy_throughput(df)
    assert len(energy) == len(df)
    assert (np.diff(energy) >= 0).all()
    assert abs(energy.iloc[-1] - 7.4) / 7.4 < 0.1
    print("✓ test_energy_throughput passed")


def test_dq_dv_computation():
    v = np.linspace(3.0, 4.2, 500)
    q = np.linspace(0.0, 2.0, 500)
    grid_v, dq_dv = compute_dq_dv(v, q, v_min=3.0, v_max=4.2, n_points=50)
    assert len(grid_v) == 50
    assert len(dq_dv) == 50
    assert (dq_dv >= 0).all()
    print("✓ test_dq_dv_computation passed")


def test_extract_features_pipeline():
    df = sample_synthetic_telemetry(300)
    out = extract_features(df)
    expected_cols = [
        "soc", "soh", "capacity_fade", "internal_resistance_ohm",
        "temp_gradient_C_s", "volt_gradient_V_s", "energy_throughput_Wh"
    ]
    for c in expected_cols:
        assert c in out.columns
        assert not out[c].isna().all()
    print("✓ test_extract_features_pipeline passed")


if __name__ == "__main__":
    test_soc_bounds_and_integration()
    test_soh_and_capacity_fade()
    test_internal_resistance_step()
    test_gradients()
    test_energy_throughput()
    test_dq_dv_computation()
    test_extract_features_pipeline()
    print("\nAll feature tests passed successfully!")
