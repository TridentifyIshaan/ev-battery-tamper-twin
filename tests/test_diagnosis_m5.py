"""Unit tests for Model M5 Root-Cause Diagnostic Classifier & Parameter Attribution."""
import numpy as np
import pandas as pd
import pytest

from battery_loader.diagnosis_m5 import (
    DiagnosticReport, FaultOrigin, M5DiagnosticClassifier,
)
from battery_loader.physics_m1 import M1Model


@pytest.fixture
def clean_synthetic_window():
    n = 256
    t = np.linspace(0, n, n)
    dt = np.full(n, 1.0)
    i = np.where(np.sin(0.05 * t) > 0, -2.0, 0.0)
    coulomb = np.cumsum(i * dt) / 3600.0
    v = 3.85 + (0.8 / 2.0) * coulomb - 0.0125 * np.abs(i)
    temp = 25.0 + np.cumsum((i ** 2) * 0.0125 * dt) / 48.2
    return np.column_stack([v, i, temp, dt]).astype(np.float32)


def test_m5_initialization():
    m5 = M5DiagnosticClassifier()
    assert m5.m1_model is not None
    assert not m5.is_fitted
    assert len(m5.FEATURE_NAMES) == 12


def test_m5_rule_based_diagnosis_clean(clean_synthetic_window):
    m5 = M5DiagnosticClassifier()
    feature_row = {
        "anomaly_score": 0.03,
        "discrepancy": 1.2,
        "oracle_norm": 0.01,
        "cusum_statistic": 0.0,
        "soft_weight_m2": 0.99,
        "charge_balance_error": 0.005,
        "energy_balance_error": 0.008,
        "thermal_rate_violation": 0.0,
    }
    report = m5.diagnose_window(clean_synthetic_window, feature_row)
    assert isinstance(report, DiagnosticReport)
    assert report.origin == FaultOrigin.NORMAL
    assert report.fault_family == "genuine_aging"
    assert report.severity < 0.20
    assert report.two_views_agree is True
    assert "Normal healthy degradation" in report.maintenance_action


def test_m5_rule_based_diagnosis_voltage_bias(clean_synthetic_window):
    m5 = M5DiagnosticClassifier()
    w_corrupted = clean_synthetic_window.copy()
    w_corrupted[:, 0] += 0.25  # +250mV bias

    feature_row = {
        "anomaly_score": 0.85,
        "discrepancy": 18.5,
        "oracle_norm": 0.35,
        "cusum_statistic": 12.0,
        "soft_weight_m2": 0.0,
        "charge_balance_error": 0.02,
        "energy_balance_error": 0.01,
        "thermal_rate_violation": 0.0,
    }
    report = m5.diagnose_window(w_corrupted, feature_row)
    assert report.origin == FaultOrigin.SENSOR_VOLTAGE
    assert report.severity > 0.50
    assert "voltage sense circuit" in report.maintenance_action.lower()


def test_m5_rule_based_diagnosis_thermal_spoof(clean_synthetic_window):
    m5 = M5DiagnosticClassifier()
    w_corrupted = clean_synthetic_window.copy()
    w_corrupted[:, 2] += 30.0  # +30C thermal spoof

    feature_row = {
        "anomaly_score": 0.75,
        "discrepancy": 8.0,
        "oracle_norm": 0.40,
        "cusum_statistic": 5.0,
        "soft_weight_m2": 0.05,
        "charge_balance_error": 0.01,
        "energy_balance_error": 0.01,
        "thermal_rate_violation": 0.05,
    }
    report = m5.diagnose_window(w_corrupted, feature_row)
    assert report.origin == FaultOrigin.SENSOR_TEMP
    assert "thermistor" in report.maintenance_action.lower()


def test_m5_train_and_predict(clean_synthetic_window):
    m5 = M5DiagnosticClassifier(random_state=42)
    n_samples = 40
    rng = np.random.default_rng(42)

    X_list = []
    y_fam = []
    for idx in range(n_samples):
        if idx < 20:
            row = [90.0, 90.5, 90.2, 0.2, 0.5, 0.01, 0.008, 0.0, 0.01, 0.03, 0.99, 0.0]
            y_fam.append("genuine_aging")
        else:
            row = [85.0, 95.0, 85.0, -2.5, 10.0, 0.15, 0.02, 0.03, 0.35, 0.75, 0.05, 15.0]
            y_fam.append("bias_injection")
        X_list.append(row)

    X = pd.DataFrame(X_list, columns=m5.FEATURE_NAMES)
    m5.fit(X, y_fam)
    assert m5.is_fitted

    report_clean = m5.diagnose_window(clean_synthetic_window, X.iloc[0])
    assert report_clean.fault_family == "genuine_aging"

    report_attack = m5.diagnose_window(clean_synthetic_window, X.iloc[25])
    assert report_attack.fault_family == "bias_injection"


def test_m5_batch_diagnose(clean_synthetic_window):
    m5 = M5DiagnosticClassifier()
    windows = np.array([clean_synthetic_window, clean_synthetic_window])
    df_feat = pd.DataFrame([
        {k: 0.01 for k in m5.FEATURE_NAMES},
        {k: 0.50 for k in m5.FEATURE_NAMES},
    ])
    reports = m5.batch_diagnose(windows, df_feat)
    assert len(reports) == 2
    assert isinstance(reports[0], DiagnosticReport)
    assert isinstance(reports[1], DiagnosticReport)


def test_m5_can_bus_agreement_requires_physical_evidence(clean_synthetic_window):
    m5 = M5DiagnosticClassifier()
    # Rule-based path routes this row to CAN_BUS_COMM (no oracle / thermal / CUSUM signal)
    feature_row = {
        "anomaly_score": 0.60, "discrepancy": 5.0, "oracle_norm": 0.02,
        "cusum_statistic": 0.0, "soft_weight_m2": 0.3, "charge_balance_error": 0.0,
        "energy_balance_error": 0.0, "thermal_rate_violation": 0.0,
    }
    live = m5.diagnose_window(clean_synthetic_window, feature_row)
    assert live.origin == FaultOrigin.CAN_BUS_COMM
    assert live.two_views_agree is False  # telemetry is not frozen: the views disagree

    frozen = clean_synthetic_window.copy()
    frozen[20:, 0] = frozen[20, 0]  # stuck-at voltage frame
    stuck = m5.diagnose_window(frozen, feature_row)
    assert stuck.two_views_agree is True
