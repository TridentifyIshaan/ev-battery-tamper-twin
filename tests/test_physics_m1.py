"""Unit tests for M1 physics and consistency engine."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


# --- LFP plateau observability -------------------------------------------------

def _lfp_window(scale_current=1.0, v_bias=0.0, soh=85.0, t0=24.0, n=512, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    i = np.where(np.sin(0.02 * t) > 0, -2.5, 0.0) + rng.normal(0, 0.05, n)
    r = 0.018 * (1.0 + (1.0 - soh / 100.0))
    v = 3.30 + 0.025 * np.cumsum(i) / 3600.0 - r * np.abs(i)
    temp = t0 + np.cumsum(i ** 2 * r) / 52.0
    return pd.DataFrame({"time_s": t, "voltage_V": v + v_bias,
                         "current_A": i * scale_current, "temperature_C": temp})


def _lfp_model():
    from battery_loader.physics_m1 import ThermalParams
    return M1Model(ecm=ECMParams(chemistry="LFP", r0=0.018),
                   thermal=ThermalParams(mc=52.0, hA=0.16, t_ambient=25.0))


def test_lfp_ocv_is_monotonic_with_plateau():
    ecm = ECMParams(chemistry="LFP")
    soc = np.linspace(0, 1, 501)
    assert np.all(np.diff(ecm.ocv(soc)) > 0)
    lo, hi = ecm.plateau_soc_range()
    assert lo < 0.25 and hi > 0.75
    assert ecm.ocv(hi) - ecm.ocv(lo) < 0.1          # < 100 mV across the plateau
    assert ECMParams(chemistry="NMC").plateau_soc_range() is None


def test_pulse_impedance_recovers_r():
    from battery_loader.physics_m1 import pulse_impedance
    i = np.repeat([0.0, -3.0, 0.0, -3.0], 50)
    v = 3.3 + 0.02 * i
    assert pulse_impedance(v, i) == pytest.approx(0.02, rel=1e-6)
    assert np.isnan(pulse_impedance(v, np.zeros_like(i)))


def test_lfp_clean_plateau_window_is_consistent():
    c = evaluate_m1_consistency(_lfp_window(), _lfp_model())
    assert not c.ocv_observable
    assert c.is_consistent
    # The legacy linear charge check misreads the flat plateau as a violation
    legacy = evaluate_m1_consistency(_lfp_window(), _lfp_model(), plateau_aware=False)
    assert not legacy.is_consistent


def test_lfp_current_under_reporting_detected_on_plateau():
    c = evaluate_m1_consistency(_lfp_window(scale_current=0.5), _lfp_model())
    assert not c.is_consistent
    assert c.impedance_ratio > 1.8          # |dV/dI| doubles when current is halved


def test_lfp_current_over_reporting_detected_on_plateau():
    c = evaluate_m1_consistency(_lfp_window(scale_current=2.5), _lfp_model())
    assert not c.is_consistent
    assert c.impedance_ratio < 0.85


def test_nmc_unchanged_by_plateau_awareness():
    n = 300
    t = np.arange(n, dtype=float)
    i = np.where(np.sin(0.05 * t) > 0, -2.0, 0.0)
    v = 3.85 + 0.4 * np.cumsum(i) / 3600.0 - 0.0125 * np.abs(i)
    df = pd.DataFrame({"time_s": t, "voltage_V": v, "current_A": i,
                       "temperature_C": 25.0 + np.cumsum(i ** 2 * 0.0125) / 48.2})
    a = evaluate_m1_consistency(df, M1Model())
    b = evaluate_m1_consistency(df, M1Model(), plateau_aware=False)
    assert a.is_consistent == b.is_consistent
    assert a.charge_balance_error == b.charge_balance_error
    assert a.ocv_observable
