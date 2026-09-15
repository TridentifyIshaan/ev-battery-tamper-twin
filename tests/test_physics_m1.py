"""Unit tests for M1 physics and consistency engine."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_loader.physics_m1 import (
    ECMParams,
    M1Model,
    ThermalParams,
    evaluate_m1_consistency,
)


def sample_consistent_trace(n: int = 500) -> pd.DataFrame:
    t = np.arange(n, dtype="float64")
    # Small continuous sinusoidal current
    i = 1.0 * np.sin(2 * np.pi * t / 200.0)
    soc = 0.8 - 0.05 * (t / n)
    model = M1Model()
    v = model.predict_voltage(soc, i, t)
    temp = model.predict_temperature(i, t, t_init=25.0)

    return pd.DataFrame({
        "time_s": t,
        "voltage_V": v,
        "current_A": i,
        "temperature_C": temp,
        "capacity_Ah": 2.0 * soc,
        "cycle_index": np.zeros(n),
    })


def test_ecm_voltage_prediction():
    model = M1Model()
    soc = np.array([0.9, 0.8, 0.5, 0.2, 0.1])
    i = np.array([0.0, -1.0, -2.0, 1.0, 0.0])
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    v_pred = model.predict_voltage(soc, i, t)
    assert len(v_pred) == 5
    # Voltages should lie within standard cell bounds (2.5V - 4.3V)
    assert (v_pred >= 2.5).all() and (v_pred <= 4.4).all()
    print("✓ test_ecm_voltage_prediction passed")


def test_lumped_thermal_prediction():
    model = M1Model()
    n = 100
    t = np.arange(n, dtype="float64")
    i = np.full(n, 5.0)  # High 5A current -> heating
    temp_pred = model.predict_temperature(i, t, t_init=25.0)

    assert len(temp_pred) == n
    # Temperature should rise monotonically under high continuous current
    assert temp_pred[-1] > temp_pred[0]
    assert temp_pred[0] == 25.0
    print("✓ test_lumped_thermal_prediction passed")


def test_arrhenius_rate_acceleration():
    model = M1Model()
    k_cold = model.arrhenius_rate(0.0)    # 0 deg C
    k_room = model.arrhenius_rate(25.0)   # 25 deg C
    k_hot = model.arrhenius_rate(45.0)    # 45 deg C

    # Rate must increase with temperature
    assert k_cold < k_room < k_hot
    print("✓ test_arrhenius_rate_acceleration passed")


def test_clean_trace_is_consistent():
    df = sample_consistent_trace(500)
    model = M1Model()
    cv = model.evaluate_consistency(df)
    assert cv.thermal_rate_violation == 0.0
    print("✓ test_clean_trace_is_consistent passed")


def test_unphysical_thermal_spike_triggers_violation():
    df = sample_consistent_trace(500)
    # Inject impossible thermal jump: +15 deg C in 1 second
    df.loc[250, "temperature_C"] += 15.0
    model = M1Model()
    cv = model.evaluate_consistency(df)

    assert cv.thermal_rate_violation > 10.0
    assert not cv.is_consistent
    print("✓ test_unphysical_thermal_spike_triggers_violation passed")


if __name__ == "__main__":
    test_ecm_voltage_prediction()
    test_lumped_thermal_prediction()
    test_arrhenius_rate_acceleration()
    test_clean_trace_is_consistent()
    test_unphysical_thermal_spike_triggers_violation()
    print("\nAll M1 physics tests passed successfully!")
