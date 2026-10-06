"""Verification suite for implemented framework improvements.

Tests:
1. Dynamic recursive 2RC state observer for current reconstruction (M6).
2. Parametric mismatch resilience (avoiding Inverse Crime) in M6.
3. Adaptive baseline statistical envelopes and thresholding in M5.
4. Current-variance-adaptive CUSUM slack and BMS state machine transition gating in M3.
"""
import numpy as np
import pandas as pd
import pytest

from battery_loader.diagnosis_m5 import (
    DiagnosticReport, FaultOrigin, M5DiagnosticClassifier,
)
from battery_loader.fusion_m3 import CUSUMDetector, M3HybridFusion
from battery_loader.physics_m1 import ECMParams, M1Model
from battery_loader.repair_m6 import M6PhysicsRepairEngine, RepairedTelemetry


def test_m6_recursive_current_observer():
    """Verify recursive observer reduces current reconstruction RMSE below 0.3 A."""
    m1 = M1Model()
    m6 = M6PhysicsRepairEngine(m1, nominal_capacity_ah=2.0)

    n = 512
    dt = np.full(n, 1.0)
    t = np.linspace(0, n, n)
    i_true = 2.0 * np.sin(0.03 * t) - 1.2 * np.cos(0.07 * t)
    i_true = np.clip(i_true, -3.0, 2.5)
    soc = np.clip(0.90 + np.cumsum(i_true * dt) / (2.0 * 3600.0), 0.1, 0.98)
    v_clean = m1.predict_voltage(soc, i_true, t)
    temp_clean = m1.predict_temperature(i_true, t, t_init=25.0)

    w_corrupted = np.column_stack([v_clean, i_true, temp_clean, dt])
    mask = np.zeros(n, dtype=bool)
    mask[200:340] = True
    w_corrupted[mask, 1] = 0.0  # Sensor freeze

    repaired = m6.repair_current(w_corrupted, corrupted_mask=mask, soc_estimate=float(np.mean(soc[mask])))
    assert isinstance(repaired, RepairedTelemetry)
    assert repaired.repaired_channel == "current_A"
    assert np.all(repaired.is_repaired == mask)

    # Calculate RMSE on corrupted interval
    truth = i_true[mask]
    recon = repaired.data[mask, 1]
    rmse_recon = float(np.sqrt(np.mean((recon - truth) ** 2)))
    assert rmse_recon < 0.30, f"Expected current RMSE < 0.30 A, got {rmse_recon:.3f} A"


def test_m6_parametric_mismatch_resilience():
    """Verify observer on perturbed ground-truth parameters (no inverse crime)."""
    m1_nominal = M1Model()
    m6 = M6PhysicsRepairEngine(m1_nominal, nominal_capacity_ah=2.0)

    # Perturbed ground truth
    ecm_perturbed = ECMParams(
        chemistry="NMC",
        r0=m1_nominal.ecm.r0 * 1.15,
        c1=m1_nominal.ecm.c1 * 0.80,
    )
    m1_perturbed = M1Model(ecm=ecm_perturbed)

    n = 512
    dt = np.full(n, 1.0)
    t = np.linspace(0, n, n)
    i = 2.0 * np.sin(0.03 * t) - 1.2 * np.cos(0.07 * t)
    soc = np.clip(0.90 + np.cumsum(i * dt) / (2.0 * 3600.0), 0.1, 0.98)

    rng = np.random.default_rng(42)
    v_true = m1_perturbed.predict_voltage(soc, i, t) + rng.normal(0, 0.015, n)
    temp = m1_nominal.predict_temperature(i, t, t_init=25.0)
    telemetry = np.column_stack([v_true, i, temp, dt])

    mask = np.zeros(n, dtype=bool)
    mask[150:320] = True
    w_corrupted = telemetry.copy()
    w_corrupted[mask, 0] += 0.35

    repaired = m6.repair_voltage(w_corrupted, corrupted_mask=mask, soh_anchor=90.0, soc_init=0.90)
    rmse_physics = float(np.sqrt(np.mean((repaired.data[mask, 0] - v_true[mask]) ** 2)))

    # Realistic error between 12 mV and 25 mV (reducing 350 mV bias by >80%)
    assert 0.010 <= rmse_physics <= 0.030
    assert np.all(repaired.is_repaired == mask)


def test_m5_adaptive_baseline_envelopes():
    """Verify adaptive baseline statistical envelopes eliminate magic thresholds."""
    m5 = M5DiagnosticClassifier(random_state=42)
    n = 50
    rng = np.random.default_rng(42)

    # Create baseline clean data with known statistics
    clean_data = pd.DataFrame({
        feat: rng.normal(0.02, 0.005, n) for feat in M5DiagnosticClassifier.FEATURE_NAMES
    })
    y_fam = ["genuine_aging"] * n

    m5.fit(clean_data, y_fam)
    assert len(m5.baseline_stats) == len(M5DiagnosticClassifier.FEATURE_NAMES)

    # Adaptive threshold should be mu + 3*sigma
    mu_oracle, sigma_oracle = m5.baseline_stats["oracle_norm"]
    expected_thresh = mu_oracle + 3.0 * sigma_oracle
    computed_thresh = m5.get_adaptive_threshold("oracle_norm", 3.0)
    assert abs(computed_thresh - expected_thresh) < 1e-6


def test_cusum_adaptive_slack_and_state_gating():
    """Verify current-variance-adaptive slack and BMS state machine transition gating."""
    detector = CUSUMDetector(target_mean=0.0, slack_k=1.2, threshold_h=4.5, alpha_current_var=0.2)

    # Under high current variance (dynamic transient), effective slack expands
    stat_high_var, alarm_high = detector.update(sample=1.4, current_sigma=2.5)
    # effective_k = 1.2 + 0.2 * 2.5 = 1.7 > sample 1.4 => no drift accumulation
    assert detector.s_pos == 0.0
    assert not alarm_high

    # Accumulate some drift
    detector.update(sample=4.0, current_sigma=0.0)
    assert detector.s_pos > 0.0

    # Operational state machine transition (e.g. Drive -> Park)
    detector.handle_state_transition("Park", decay_factor=0.0)
    assert detector.s_pos == 0.0
    assert detector.s_neg == 0.0
