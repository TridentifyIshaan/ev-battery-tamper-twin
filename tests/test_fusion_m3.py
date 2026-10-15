"""Tests for Model M3 Hybrid Physics-AI Fusion & Dual-Judge Residual Arbitration."""
import numpy as np
import pytest
import torch

from battery_loader.fusion_m3 import ArbitrationResult, M3HybridFusion, PINNLoss
from battery_loader.physics_m1 import M1Model
from battery_loader.sequence_models import TemporalConvNet


def test_m3_hybrid_fusion_initialization():
    fusion = M3HybridFusion()
    assert fusion.m1 is not None
    assert fusion.anomaly_threshold == 0.50
    assert fusion.tau_discrepancy == 12.0


def test_m3_estimate_m1_soh():
    fusion = M3HybridFusion()

    # Generate synthetic 512-point window
    n = 512
    v = np.linspace(3.8, 3.6, n)
    i = np.where(np.sin(np.linspace(0, 10, n)) > 0, -2.0, 0.0)
    temp = np.full(n, 25.0)
    dt = np.full(n, 1.0)
    raw_window = np.column_stack([v, i, temp, dt])

    soh_m1 = fusion.estimate_m1_soh(raw_window)
    assert 50.0 <= soh_m1 <= 100.0


def test_m3_evaluate_window_clean():
    m2 = TemporalConvNet(in_channels=4, num_channels=(16, 16), kernel_size=3)
    fusion = M3HybridFusion(m2_model=m2, tau_discrepancy=15.0)

    # Clean window with realistic ohmic drop
    n = 512
    v = np.linspace(3.8, 3.75, n)
    i = np.where(np.sin(np.linspace(0, 10, n)) > 0, -2.0, 0.0)
    v = v - 0.025 * np.abs(i)
    temp = np.full(n, 25.0)
    dt = np.full(n, 1.0)
    raw_window = np.column_stack([v, i, temp, dt])
    norm_window = (raw_window - np.mean(raw_window, axis=0)) / (np.std(raw_window, axis=0) + 1e-4)

    res = fusion.evaluate_window(raw_window=raw_window, norm_window=norm_window, y_true=90.0)
    assert isinstance(res, ArbitrationResult)
    assert res.y_true == 90.0
    assert 0.0 <= res.soh_m3 <= 105.0
    assert res.discrepancy >= 0.0
    assert res.anomaly_score >= 0.0
    assert res.oracle_consistent is True
    assert res.is_attack_flagged is False


def test_m3_evaluate_window_attacked_thermal_spoof():
    m2 = TemporalConvNet(in_channels=4, num_channels=(16, 16), kernel_size=3)
    fusion = M3HybridFusion(m2_model=m2, anomaly_threshold=0.50)

    # Corrupted window: extreme temperature spike while current is 0 (thermal spoof attack)
    n = 512
    v = np.full(n, 3.7)
    i = np.zeros(n)  # zero current
    temp = np.linspace(25.0, 75.0, n)  # 50 deg jump in 500s without current
    dt = np.full(n, 1.0)
    raw_window = np.column_stack([v, i, temp, dt])
    norm_window = (raw_window - np.mean(raw_window, axis=0)) / (np.std(raw_window, axis=0) + 1e-4)

    res = fusion.evaluate_window(raw_window=raw_window, norm_window=norm_window, y_true=85.0)
    # The M1 oracle must detect thermal rate violation
    assert res.thermal_rate_violation > 0.0
    assert res.oracle_norm > 0.0
    assert res.is_attack_flagged is True


def test_m3_arbitration_batch():
    m2 = TemporalConvNet(in_channels=4, num_channels=(16, 16), kernel_size=3)
    fusion = M3HybridFusion(m2_model=m2, anomaly_threshold=0.50)

    # Batch of 4 windows: 2 clean, 2 attacked
    n = 512
    raw_wins = []
    norm_wins = []
    true_sohs = [92.0, 88.0, 85.0, 80.0]
    attack_labels = [False, False, True, True]

    for is_attack in attack_labels:
        v = np.linspace(3.8, 3.75, n)
        i = np.where(np.sin(np.linspace(0, 10, n)) > 0, -2.0, 0.0)
        v = v - 0.025 * np.abs(i)
        temp = np.linspace(25.0, 27.0, n)
        dt = np.full(n, 1.0)

        if is_attack:
            # Inject extreme voltage anomaly and thermal drift
            v = v + 0.5 * np.sqrt(np.linspace(0, 1, n))
            temp = temp + 30.0 * np.linspace(0, 1, n)

        raw = np.column_stack([v, i, temp, dt])
        norm = raw.copy()
        raw_wins.append(raw)
        norm_wins.append(norm)

    raw_arr = np.array(raw_wins)
    norm_arr = np.array(norm_wins)
    y_arr = np.array(true_sohs)
    att_arr = np.array(attack_labels)

    df, metrics = fusion.evaluate_arbitration_batch(
        raw_windows=raw_arr,
        norm_windows=norm_arr,
        true_sohs=y_arr,
        attack_labels=att_arr,
    )

    assert len(df) == 4
    assert "m3_rmse" in metrics
    assert "detection_accuracy" in metrics
    assert metrics["detection_tpr"] == 1.0
    assert metrics["detection_fpr"] == 0.0


def test_pinn_loss_gradients():
    loss_fn = PINNLoss(lambda_res=1.0, lambda_phys=0.5)

    B = 8
    soh_pred = torch.randn(B, requires_grad=True)
    res_pred = torch.randn(B, requires_grad=True)
    sig_pred = (torch.rand(B) + 0.1).requires_grad_(True)
    soh_target = torch.randn(B)
    res_target = torch.randn(B)
    oracle_penalty = torch.rand(B)

    loss = loss_fn(
        soh_pred=soh_pred,
        residual_pred=res_pred,
        sigma_pred=sig_pred,
        soh_target=soh_target,
        residual_target=res_target,
        oracle_penalty=oracle_penalty,
    )

    assert loss.item() > 0.0
    loss.backward()

    assert soh_pred.grad is not None
    assert res_pred.grad is not None
    assert sig_pred.grad is not None


def test_soft_bayesian_blending():
    fusion_soft = M3HybridFusion(mode="soft", anomaly_threshold=0.50, soft_steepness=12.0)
    # High confidence (low anomaly)
    w_clean = fusion_soft.compute_soft_weight(0.10)
    assert w_clean > 0.95

    # Near threshold
    w_boundary = fusion_soft.compute_soft_weight(0.50)
    assert abs(w_boundary - 0.50) < 1e-4

    # Severe anomaly
    w_attack = fusion_soft.compute_soft_weight(0.90)
    assert w_attack < 0.05

    # Monotonicity test
    scores = np.linspace(0.0, 1.0, 20)
    weights = [fusion_soft.compute_soft_weight(s) for s in scores]
    assert all(weights[i] >= weights[i + 1] for i in range(len(weights) - 1))


def test_cusum_detector():
    from battery_loader.fusion_m3 import CUSUMDetector

    detector = CUSUMDetector(target_mean=0.0, slack_k=1.0, threshold_h=4.0)

    # Clean stream: zero mean with small noise should never alarm
    rng = np.random.default_rng(123)
    clean_samples = rng.normal(0.0, 0.3, 20)
    for s in clean_samples:
        stat, alarm = detector.update(s)
        assert not alarm

    # Persistent stealth micro-drift stream (+2.0 offset)
    detector.reset()
    alarms = []
    for _ in range(10):
        stat, alarm = detector.update(2.0)
        alarms.append(alarm)

    # Should detect micro-drift within 4 iterations
    assert any(alarms)
    first_alarm_step = alarms.index(True)
    assert first_alarm_step <= 4


def test_chemistry_adaptive_ocv():
    from battery_loader.physics_m1 import ECMParams, M1Model, evaluate_m1_consistency
    import pandas as pd

    ecm_nmc = ECMParams(chemistry="NMC")
    ecm_lfp = ECMParams(chemistry="LFP")

    # NMC has standard steep curve from 3.12V to 4.22V
    assert ecm_nmc.ocv(0.0) < 3.20
    assert ecm_nmc.ocv(1.0) > 4.10

    # LFP has characteristic flat plateau around 3.22V - 3.25V
    lfp_mid = ecm_lfp.ocv(0.5)
    assert 3.20 <= lfp_mid <= 3.35

    # Check chemistry-adaptive discharge ceiling
    model_lfp = M1Model(ecm=ecm_lfp)
    df_lfp_attack = pd.DataFrame({
        "time_s": np.arange(100),
        "voltage_V": np.full(100, 3.55),  # 3.55V under discharge violates LFP ceiling (3.45V)
        "current_A": np.full(100, -2.0),
        "temperature_C": np.full(100, 25.0),
    })
    c_lfp = evaluate_m1_consistency(df_lfp_attack, model=model_lfp)
    assert not c_lfp.is_consistent



def test_cusum_resets_between_streams():
    from battery_loader.fusion_m3 import CUSUMDetector

    n = 512
    i = np.where(np.sin(np.linspace(0, 10, n)) > 0, -2.0, 0.0)
    v = np.linspace(3.8, 3.75, n) - 0.025 * np.abs(i)
    raw = np.column_stack([v, i, np.linspace(25.0, 25.5, n), np.full(n, 1.0)])

    def make_fusion():
        det = CUSUMDetector(target_mean=0.0, slack_k=1.0, threshold_h=4.0, alpha_current_var=0.0)
        return M3HybridFusion(enable_cusum=True, cusum_detector=det)

    soh_m1 = make_fusion().estimate_m1_soh(raw)
    # Without M2 the fusion uses y_true as the M2 estimate, so y_true sets the discrepancy.
    # Stream A drifts by 10 % SOH per window; stream B has zero discrepancy.
    y_true = np.array([soh_m1 + 10.0] * 3 + [soh_m1] * 3)
    raws = np.array([raw] * 6)

    df_carry, _ = make_fusion().evaluate_arbitration_batch(raws, None, y_true)
    assert df_carry["cusum_flagged"].iloc[3:].all()

    streams = np.array(["a"] * 3 + ["b"] * 3)
    df_reset, _ = make_fusion().evaluate_arbitration_batch(raws, None, y_true, stream_ids=streams)
    assert df_reset["cusum_flagged"].iloc[:3].any()
    assert not df_reset["cusum_flagged"].iloc[3:].any()
    assert list(df_reset["stream_id"]) == list(streams)
