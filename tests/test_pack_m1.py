"""Unit tests for pack-level series-string invariants."""
import numpy as np
import pytest

from battery_loader.diagnosis_m5 import FaultOrigin
from battery_loader.pack_m1 import (
    PackTopology, calibrate_pulse_impedance, evaluate_pack_consistency, simulate_pack,
)
from battery_loader.physics_m1 import ECMParams

ECM = ECMParams(r0=0.0125, r1=0.0084, c1=184.0, r2=0.0152, c2=942.0)
TOPO = PackTopology(n_series=24)


@pytest.fixture(scope="module")
def r_ref():
    cal = simulate_pack(TOPO, ECM, seed=1, n_steps=400)
    return calibrate_pulse_impedance(cal.cell_voltages, cal.current_a)


@pytest.fixture
def drive():
    return simulate_pack(TOPO, ECM, seed=1, n_steps=400, soc0=0.45)


def measured(p, seed=0):
    rng = np.random.default_rng(seed)
    vc = p.cell_voltages + rng.normal(0, 0.001, p.cell_voltages.shape)
    vp = p.pack_voltage + rng.normal(0, 0.02, len(p.pack_voltage))
    i = p.current_a + rng.normal(0, 0.01, len(p.current_a))
    return vc, vp, i


def test_clean_pack_is_normal(drive, r_ref):
    r = evaluate_pack_consistency(*measured(drive), r_ref=r_ref)
    assert r.origin == FaultOrigin.NORMAL
    assert not r.string_sum_violated and not r.current_sensor_suspect
    assert r.common_impedance_ratio == pytest.approx(1.0, abs=0.03)


def test_single_cell_channel_is_isolated(drive, r_ref):
    vc, vp, i = measured(drive)
    vc[:, 7] += 0.15
    r = evaluate_pack_consistency(vc, vp, i, r_ref=r_ref)
    assert r.detail == "CELL_VOLTAGE_CHANNEL"
    assert r.suspect_cells == [7]
    assert r.string_sum_residual_v == pytest.approx(-0.15, abs=0.01)


def test_two_cell_channels_are_isolated(drive, r_ref):
    vc, vp, i = measured(drive)
    vc[:, 3] -= 0.1
    vc[:, 20] -= 0.1
    r = evaluate_pack_consistency(vc, vp, i, r_ref=r_ref)
    assert sorted(r.suspect_cells) == [3, 20]


def test_pack_voltage_sensor_fault(drive, r_ref):
    vc, vp, i = measured(drive)
    r = evaluate_pack_consistency(vc, vp + 0.4, i, r_ref=r_ref)
    assert r.detail == "PACK_VOLTAGE_SENSOR"
    assert r.suspect_cells == []


@pytest.mark.parametrize("gain", [0.75, 1.25])
def test_shared_current_sensor_gain(drive, r_ref, gain):
    vc, vp, i = measured(drive)
    r = evaluate_pack_consistency(vc, vp, i * gain, r_ref=r_ref)
    assert r.origin == FaultOrigin.SENSOR_CURRENT
    assert r.common_impedance_ratio == pytest.approx(1 / gain, rel=0.05)
    assert not r.string_sum_violated


def test_weak_cell_with_intact_sum_is_imbalance_not_attack(drive, r_ref):
    p = drive
    p.cell_voltages[:, 11] -= 0.12          # genuinely low cell ...
    p.pack_voltage = p.pack_voltage - 0.12  # ... the pack sensor sees it too
    r = evaluate_pack_consistency(*measured(p), r_ref=r_ref)
    assert r.detail == "CELL_IMBALANCE"
    assert r.outlier_cells == [11]
    assert r.origin == FaultOrigin.CELL_INTERNAL
