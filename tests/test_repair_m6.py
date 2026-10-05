"""Unit tests for Model M6 Physics-Constrained Repair & State Reconstruction."""
import numpy as np
import pytest

from battery_loader.physics_m1 import M1Model
from battery_loader.repair_m6 import M6PhysicsRepairEngine, RepairedTelemetry


@pytest.fixture
def clean_synthetic_window():
    n = 256
    t = np.linspace(0, n, n)
    dt = np.full(n, 1.0)
    i = np.where(np.sin(0.05 * t) > 0, -2.5, 0.0)
    coulomb = np.cumsum(i * dt) / 3600.0
    r0 = 0.0125
    v = 3.85 + (0.8 / 2.0) * coulomb - r0 * np.abs(i)
    temp = 25.0 + np.cumsum((i ** 2) * r0 * dt) / 48.2
    return np.column_stack([v, i, temp, dt]).astype(np.float32)


def test_m6_initialization():
    m6 = M6PhysicsRepairEngine()
    assert m6.m1_model is not None
    assert m6.nominal_capacity_ah == 2.0


def test_m6_voltage_repair(clean_synthetic_window):
    m6 = M6PhysicsRepairEngine()
    w_corrupted = clean_synthetic_window.copy()
    n = len(w_corrupted)
    mask = np.zeros(n, dtype=bool)
    mask[50:150] = True
    w_corrupted[mask, 0] += 0.35  # +350 mV spoof attack

    repaired = m6.repair_voltage(w_corrupted, corrupted_mask=mask)
    assert isinstance(repaired, RepairedTelemetry)
    assert repaired.repaired_channel == "voltage_V"
    assert np.all(repaired.is_repaired == mask)
    assert repaired.reconstruction_method == "Forward_2RC_Thévenin_Observer"

    # Verify that repaired voltage is significantly closer to ground truth than corrupted
    truth = clean_synthetic_window[mask, 0]
    corrupted_err = np.mean(np.abs(w_corrupted[mask, 0] - truth))
    repaired_err = np.mean(np.abs(repaired.data[mask, 0] - truth))
    assert repaired_err < corrupted_err
    assert repaired_err < 0.10  # Sub-100mV physics reconstruction accuracy


def test_m6_current_repair(clean_synthetic_window):
    m6 = M6PhysicsRepairEngine()
    w_corrupted = clean_synthetic_window.copy()
    n = len(w_corrupted)
    mask = np.zeros(n, dtype=bool)
    mask[60:120] = True
    w_corrupted[mask, 1] *= 2.5  # +150% current scaling

    repaired = m6.repair_current(w_corrupted, corrupted_mask=mask)
    assert repaired.repaired_channel == "current_A"
    assert np.all(repaired.is_repaired == mask)
    assert repaired.reconstruction_method == "Inverse_ECM_Observer"


def test_m6_temperature_repair(clean_synthetic_window):
    m6 = M6PhysicsRepairEngine()
    w_corrupted = clean_synthetic_window.copy()
    n = len(w_corrupted)
    mask = np.zeros(n, dtype=bool)
    mask[80:180] = True
    w_corrupted[mask, 2] += 25.0  # +25C thermal spoof

    repaired = m6.repair_temperature(w_corrupted, corrupted_mask=mask, t_init=25.0)
    assert repaired.repaired_channel == "temperature_C"
    assert np.all(repaired.is_repaired == mask)
    assert repaired.reconstruction_method == "Lumped_Thermal_Integrator"

    truth = clean_synthetic_window[mask, 2]
    corrupted_err = np.mean(np.abs(w_corrupted[mask, 2] - truth))
    repaired_err = np.mean(np.abs(repaired.data[mask, 2] - truth))
    assert repaired_err < corrupted_err


def test_m6_benchmark_vs_naive_interpolation(clean_synthetic_window):
    m6 = M6PhysicsRepairEngine()
    metrics = m6.benchmark_repair_vs_ground_truth(
        clean_synthetic_window,
        corrupted_channel="voltage_V",
        attack_type="bias",
        attack_magnitude=0.30
    )
    assert "physics_recon_rmse" in metrics
    assert "naive_interp_rmse" in metrics
    assert metrics["physics_recon_rmse"] < metrics["corrupted_rmse"]
    assert metrics["rmse_reduction_pct"] >= 0.0


def test_m6_non_negotiable_flag(clean_synthetic_window):
    m6 = M6PhysicsRepairEngine()
    w_corrupted = clean_synthetic_window.copy()
    mask = np.array([True if i % 2 == 0 else False for i in range(len(w_corrupted))])

    repaired = m6.repair_voltage(w_corrupted, corrupted_mask=mask)
    # The flag must exactly track the corrupted indices
    assert np.array_equal(repaired.is_repaired, mask)
    assert repaired.data.shape == clean_synthetic_window.shape
