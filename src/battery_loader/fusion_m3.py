"""Model M3: Hybrid Physics-AI Fusion & Dual-Judge Residual Arbitration.

Fuses Model M1 (Physics & Chemistry Trust Anchor) with Model M2 (Data-Driven Sequence AI / SSM)
to form the asymmetric Two Independent Judges framework:
- Judge 1 (M1): Deterministic 2RC ECM, lumped thermal balance, and 4-element Physical Consistency Oracle.
- Judge 2 (M2): High-capacity deep sequence model (Mamba SSM / TCN / Bi-LSTM) with uncertainty estimation.
- Fusion Engine (M3): Residual arbitration (y_M3 = y_M1 + r_B), inter-judge discrepancy detection,
  and Physics-Informed Neural Network (PINN) loss formulation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .physics_m1 import ConsistencyVector, M1Model, evaluate_m1_consistency

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class ArbitrationResult:
    """Individual telemetry window evaluation under the Two Independent Judges."""

    soh_m1: float
    soh_m2: float
    soh_m3: float
    residual_pred: float
    residual_true: Optional[float]
    uncertainty_sigma: float
    discrepancy: float
    charge_balance_error: float
    energy_balance_error: float
    thermal_rate_violation: float
    monotonicity_violation: float
    oracle_norm: float
    oracle_consistent: bool
    anomaly_score: float
    is_attack_flagged: bool
    y_true: Optional[float] = None
    soft_weight_m2: float = 1.0
    cusum_statistic: float = 0.0
    cusum_flagged: bool = False


class CUSUMDetector:
    """Two-sided Cumulative Sum (CUSUM) quality control detector for streaming battery windows.

    Designed to detect persistent stealth micro-attacks (e.g. +10mV bias,
    sub-threshold drift, 3% current scaling) that accumulate across multiple
    consecutive windows without tripping single-window thresholds.

    Parameters
    ----------
    target_mean : float
        Nominal expected value of the residual or discrepancy under clean operation (default 0.0).
    slack_k : float
        Allowance / reference parameter K. Absorbs small stochastic noise.
    threshold_h : float
        Decision threshold H for raising a temporal persistent tamper alert.
    """

    def __init__(
        self,
        target_mean: float = 0.0,
        slack_k: float = 1.5,
        threshold_h: float = 5.0,
        alpha_current_var: float = 0.15,
    ) -> None:
        self.target_mean = float(target_mean)
        self.slack_k = float(slack_k)
        self.base_slack_k = float(slack_k)
        self.threshold_h = float(threshold_h)
        self.alpha_current_var = float(alpha_current_var)
        self.s_pos: float = 0.0
        self.s_neg: float = 0.0
        self.history: List[Dict[str, Any]] = []

    def update(self, sample: float, current_sigma: Optional[float] = None) -> Tuple[float, bool]:
        """Ingest next window residual or discrepancy, update CUSUM statistics.

        Parameters
        ----------
        sample : float
            Scalar residual or discrepancy value from current window.
        current_sigma : float, optional
            Current standard deviation within window to adapt slack to driving transients:
            K[k] = K_0 + alpha * sigma_I[k]

        Returns
        -------
        Tuple[float, bool]
            (max_cusum_stat, is_alarm)
        """
        effective_k = self.base_slack_k
        if current_sigma is not None:
            effective_k += self.alpha_current_var * float(current_sigma)

        dev = float(sample) - self.target_mean
        self.s_pos = max(0.0, self.s_pos + dev - effective_k)
        self.s_neg = max(0.0, self.s_neg - dev - effective_k)
        stat = max(self.s_pos, self.s_neg)
        is_alarm = bool(stat >= self.threshold_h)
        self.history.append({
            "sample": round(float(sample), 4),
            "effective_k": round(float(effective_k), 4),
            "s_pos": round(float(self.s_pos), 4),
            "s_neg": round(float(self.s_neg), 4),
            "stat": round(float(stat), 4),
            "is_alarm": is_alarm,
        })
        return round(float(stat), 4), is_alarm

    def handle_state_transition(self, new_state: str, decay_factor: float = 0.0) -> None:
        """BMS Operational State Machine Gating (Drive <-> Charge <-> Park).

        Resets or decays cumulative drift registers across regime shifts
        to prevent spurious alarms caused by thermal chiller kicks or contactor switching.
        """
        if decay_factor <= 0.0:
            self.reset()
        else:
            self.s_pos = max(0.0, self.s_pos * decay_factor)
            self.s_neg = max(0.0, self.s_neg * decay_factor)

    def reset(self) -> None:
        """Reset cumulative registers."""
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.history.clear()


class M3HybridFusion:
    """Stage 5 Hybrid Physics-AI Fusion & Arbitration Engine.

    Parameters
    ----------
    m1_model : M1Model
        Calibrated physics & chemistry trust anchor.
    m2_model : Any
        Trained PyTorch sequence model (MambaSSM, TemporalConvNet, or BiLSTMAttention).
    device : str
        Target computation device ('cpu', 'cuda', 'mps').
    anomaly_threshold : float
        Decision threshold for composite anomaly score (default 0.55).
    tau_discrepancy : float
        Discrepancy normalization scale in % SOH (default 14.0%).
    alpha : float
        Relative weighting between discrepancy score and physical oracle score.
    gamma_oracle : float
        Weighting coefficient for physical consistency oracle violation norm.
    delta_max_residual : float
        Maximum allowable bounded neural residual magnitude (default 3.0%).
    mode : str
        Arbitration mode: 'hard' (binary quarantine fallback) or 'soft' (smooth Bayesian confidence blending).
    soft_steepness : float
        Logistic steepness beta for continuous Bayesian confidence weighting (default 12.0).
    enable_cusum : bool
        Whether to enable multi-window temporal CUSUM tracking for stealth micro-attacks.
    cusum_detector : Optional[CUSUMDetector]
        Optional custom CUSUMDetector instance.
    """

    def __init__(
        self,
        m1_model: Optional[M1Model] = None,
        m2_model: Optional[Any] = None,
        device: str = "cpu",
        anomaly_threshold: float = 0.50,
        tau_discrepancy: float = 12.0,
        alpha: float = 0.5,
        gamma_oracle: float = 1.0,
        delta_max_residual: float = 3.0,
        mode: str = "hard",
        soft_steepness: float = 12.0,
        enable_cusum: bool = False,
        cusum_detector: Optional[CUSUMDetector] = None,
        oracle_scales: Optional[Dict[str, float]] = None,
        discrepancy_offset: float = 0.0,
    ) -> None:
        self.m1 = m1_model if m1_model is not None else M1Model()
        self.m2 = m2_model
        self.device = device
        self.anomaly_threshold = anomaly_threshold
        self.tau_discrepancy = tau_discrepancy
        self.alpha = alpha
        self.gamma_oracle = gamma_oracle
        self.delta_max_residual = delta_max_residual
        self.mode = mode
        self.soft_steepness = soft_steepness
        self.enable_cusum = enable_cusum
        # Real-data calibration (both learned from clean trusted windows):
        # oracle_scales: typical clean size of each oracle error ("charge", "energy",
        #   "thermal"); errors are divided by it before forming the oracle norm.
        # discrepancy_offset: typical clean |SOH_M2 - SOH_M1|, subtracted before scoring.
        self.oracle_scales = dict(oracle_scales) if oracle_scales else None
        self.discrepancy_offset = float(discrepancy_offset)
        self.cusum_detector = (
            cusum_detector
            if cusum_detector is not None
            else (CUSUMDetector(target_mean=0.0, slack_k=1.5, threshold_h=5.0) if enable_cusum else None)
        )

        if self.m2 is not None and TORCH_AVAILABLE and isinstance(self.m2, nn.Module):
            self.m2.to(self.device)
            self.m2.eval()

    def compute_soft_weight(self, anomaly_score: float) -> float:
        """Compute smooth C^inf continuous Bayesian confidence weight for Model M2."""
        z = self.soft_steepness * (anomaly_score - self.anomaly_threshold)
        z_clamped = np.clip(z, -30.0, 30.0)
        return float(1.0 / (1.0 + np.exp(z_clamped)))

    def estimate_m1_soh(
        self,
        raw_window: np.ndarray,
        nominal_capacity_ah: float = 2.0,
        baseline_r0: Optional[float] = None,
    ) -> float:
        """Estimate SOH from M1 physics using apparent internal resistance and Coulomb integration.

        Parameters
        ----------
        raw_window : np.ndarray
            Matrix of shape (L, 4) with columns [voltage_V, current_A, temperature_C, dt_s].
        nominal_capacity_ah : float
            Nominal fresh-cell capacity in Ampere-hours.
        baseline_r0 : float, optional
            Fresh-cell ohmic resistance R0 from M1 calibration.
        """
        v = raw_window[:, 0]
        i = raw_window[:, 1]
        dt = raw_window[:, 3]

        r0_ref = baseline_r0 if baseline_r0 is not None else self.m1.ecm.r0

        # Dynamic apparent internal resistance estimation
        di = np.diff(i)
        dv = np.diff(v)
        pulse_mask = np.abs(di) > 0.5  # significant current step
        if pulse_mask.any():
            r_app = np.abs(dv[pulse_mask] / di[pulse_mask])
            r_mean = float(np.nanmedian(r_app))
        else:
            r_mean = r0_ref

        # Resistance growth ratio: R_growth ~ (R_curr - R0) / R0
        # Resistance growth correlates inversely with capacity retention: SOH ~ 100 - k * (R / R0 - 1)
        # Lithium-ion cells roughly double resistance (+100%) by end-of-life (70% SOH)
        r_ratio = r_mean / max(r0_ref, 1e-4)
        if r_mean < 0.003 and pulse_mask.any():
            # Sensor freeze / stuck-at zero impedance anomaly
            soh_est_r = 50.0
        else:
            soh_est_r = max(50.0, min(100.0, 100.0 - 100.0 * max(0.0, r_ratio - 1.0)))

        return round(float(soh_est_r), 2)

    def evaluate_window(
        self,
        raw_window: np.ndarray,
        norm_window: Optional[np.ndarray] = None,
        y_true: Optional[float] = None,
        cell_meta: Optional[Dict[str, Any]] = None,
    ) -> ArbitrationResult:
        """Execute dual-judge evaluation and residual arbitration on a single raw window.

        Parameters
        ----------
        raw_window : np.ndarray
            Shape (512, 4) in SI units [V, A, degC, s].
        norm_window : np.ndarray, optional
            Z-score normalized window of shape (512, 4) for M2.
        y_true : float, optional
            Ground-truth SOH percentage.
        cell_meta : dict, optional
            Optional metadata dictionary.
        """
        # 1. Judge 1: M1 Physics Evaluation
        soh_m1 = self.estimate_m1_soh(raw_window)

        # M1 Physical Consistency Oracle
        df_win = pd.DataFrame(
            {
                "time_s": np.cumsum(np.nan_to_num(raw_window[:, 3], nan=1.0)),
                "voltage_V": raw_window[:, 0],
                "current_A": raw_window[:, 1],
                "temperature_C": raw_window[:, 2],
            }
        )
        consistency = self.m1.evaluate_consistency(df_win)
        if self.oracle_scales:
            sc = self.oracle_scales
            oracle_norm = float(np.sqrt(
                (consistency.charge_balance_error / max(sc.get("charge", 1.0), 1e-9)) ** 2
                + (consistency.energy_balance_error / max(sc.get("energy", 1.0), 1e-9)) ** 2
                + (consistency.thermal_rate_violation / max(sc.get("thermal", 1.0), 1e-9)) ** 2
                + consistency.monotonicity_violation ** 2
            ))
        else:
            oracle_norm = float(
                np.sqrt(
                    consistency.charge_balance_error**2
                    + consistency.energy_balance_error**2
                    + consistency.thermal_rate_violation**2
                    + consistency.monotonicity_violation**2
                )
            )

        # 2. Judge 2: M2 Neural Sequence Prediction
        if self.m2 is not None and TORCH_AVAILABLE and norm_window is not None:
            tensor_x = (
                torch.from_numpy(norm_window)
                .unsqueeze(0)
                .float()
                .to(self.device)
            )
            with torch.no_grad():
                soh_m2_t, res_b_t, sig_t = self.m2(tensor_x)[:3]
                soh_m2 = float(soh_m2_t.squeeze().cpu().item())
                res_b = float(res_b_t.squeeze().cpu().item())
                sigma = float(sig_t.squeeze().cpu().item())
        else:
            # Fallback when M2 weights are not provided
            soh_m2 = float(y_true) if y_true is not None else soh_m1
            res_b = 0.0
            sigma = 1.0

        # 3. Discrepancy & Composite Anomaly Scoring
        discrepancy = float(abs(soh_m2 - soh_m1))
        # Relative discrepancy score normalized by discrepancy threshold tau_y
        disc_score = max(0.0, discrepancy - self.discrepancy_offset) / max(self.tau_discrepancy, 1e-3)
        # Normalized oracle violation score [0, 1]; with calibrated scales a clean
        # window has a norm of about 1, so 3 marks the top of the score range.
        oracle_ref = 3.0 if self.oracle_scales else 0.3
        oracle_score = min(1.0, oracle_norm / oracle_ref) if consistency.is_consistent else max(0.6, min(1.0, oracle_norm / oracle_ref))

        # Composite anomaly score
        anomaly_score = float(self.alpha * disc_score + (1.0 - self.alpha) * oracle_score)

        # Dual-judge verdict: trigger alert if composite score exceeds threshold OR physical laws are violated
        is_attack_flagged = bool((anomaly_score >= self.anomaly_threshold) or (not consistency.is_consistent))

        # 4. Residual Fusion & Arbitration (Soft Bayesian Blending vs. Hard Cutoff)
        soft_w = self.compute_soft_weight(anomaly_score)

        cusum_stat = 0.0
        cusum_flagged = False
        if self.enable_cusum and self.cusum_detector is not None:
            i_chan = raw_window[:, 1]
            current_sigma = float(np.std(i_chan)) if len(i_chan) > 0 else 0.0
            cusum_stat, cusum_flagged = self.cusum_detector.update(discrepancy, current_sigma=current_sigma)
            if cusum_flagged:
                is_attack_flagged = True
                soft_w = 0.0

        bounded_residual = float(np.clip(res_b, -self.delta_max_residual, self.delta_max_residual))

        if self.mode == "soft":
            # Smooth C^inf continuous Bayesian weighting
            effective_weight = soft_w if consistency.is_consistent else 0.0
            soh_m3 = float(np.clip(soh_m1 + effective_weight * bounded_residual, 0.0, 105.0))
        else:
            # Hard cutoff arbitration (Baseline Mode)
            if not is_attack_flagged:
                soh_m3 = float(np.clip(soh_m1 + bounded_residual, 0.0, 105.0))
            else:
                soh_m3 = float(soh_m1)  # Fallback to indestructible physical anchor

        r_true = float(y_true - soh_m1) if y_true is not None else None

        return ArbitrationResult(
            soh_m1=round(soh_m1, 2),
            soh_m2=round(soh_m2, 2),
            soh_m3=round(soh_m3, 2),
            residual_pred=round(res_b, 4),
            residual_true=round(r_true, 4) if r_true is not None else None,
            uncertainty_sigma=round(sigma, 4),
            discrepancy=round(discrepancy, 3),
            charge_balance_error=round(consistency.charge_balance_error, 4),
            energy_balance_error=round(consistency.energy_balance_error, 4),
            thermal_rate_violation=round(consistency.thermal_rate_violation, 4),
            monotonicity_violation=round(consistency.monotonicity_violation, 4),
            oracle_norm=round(oracle_norm, 4),
            oracle_consistent=consistency.is_consistent,
            anomaly_score=round(anomaly_score, 3),
            is_attack_flagged=is_attack_flagged,
            y_true=round(y_true, 2) if y_true is not None else None,
            soft_weight_m2=round(soft_w, 4),
            cusum_statistic=round(cusum_stat, 4),
            cusum_flagged=cusum_flagged,
        )

    def evaluate_arbitration_batch(
        self,
        raw_windows: np.ndarray,
        norm_windows: np.ndarray,
        true_sohs: np.ndarray,
        attack_labels: Optional[np.ndarray] = None,
        stream_ids: Optional[np.ndarray] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Evaluate a full batch of windows across M1, M2, and M3 arbitration.

        If ``stream_ids`` is given, consecutive windows sharing an id are treated as
        one telemetry stream (e.g. one drive) and the CUSUM detector is reset
        whenever the id changes, so drift accumulated in one stream cannot raise
        alarms in the next.
        """
        records = []
        n = len(raw_windows)
        prev_stream = None

        for i in range(n):
            if stream_ids is not None:
                sid = stream_ids[i]
                if sid != prev_stream and self.cusum_detector is not None:
                    self.cusum_detector.reset()
                prev_stream = sid
            res = self.evaluate_window(
                raw_window=raw_windows[i],
                norm_window=norm_windows[i] if norm_windows is not None else None,
                y_true=float(true_sohs[i]) if true_sohs is not None else None,
            )
            d = res.__dict__.copy()
            if attack_labels is not None:
                d["is_attack_true"] = bool(attack_labels[i])
            if stream_ids is not None:
                d["stream_id"] = stream_ids[i]
            records.append(d)

        df = pd.DataFrame(records)

        # Performance summary metrics
        metrics: Dict[str, float] = {}
        if "y_true" in df.columns and df["y_true"].notna().all():
            y_t = df["y_true"].values
            metrics["m1_rmse"] = float(np.sqrt(np.mean((df["soh_m1"].values - y_t) ** 2)))
            metrics["m1_mae"] = float(np.mean(np.abs(df["soh_m1"].values - y_t)))
            metrics["m2_rmse"] = float(np.sqrt(np.mean((df["soh_m2"].values - y_t) ** 2)))
            metrics["m2_mae"] = float(np.mean(np.abs(df["soh_m2"].values - y_t)))
            metrics["m3_rmse"] = float(np.sqrt(np.mean((df["soh_m3"].values - y_t) ** 2)))
            metrics["m3_mae"] = float(np.mean(np.abs(df["soh_m3"].values - y_t)))

        if attack_labels is not None:
            y_att = np.array(attack_labels, dtype=bool)
            y_pred = df["is_attack_flagged"].values
            tp = int(np.sum(y_att & y_pred))
            fp = int(np.sum((~y_att) & y_pred))
            fn = int(np.sum(y_att & (~y_pred)))
            tn = int(np.sum((~y_att) & (~y_pred)))

            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            acc = (tp + tn) / max(n, 1)

            metrics["detection_tpr"] = round(float(tpr), 4)
            metrics["detection_fpr"] = round(float(fpr), 4)
            metrics["detection_accuracy"] = round(float(acc), 4)
            metrics["tp"] = tp
            metrics["fp"] = fp
            metrics["fn"] = fn
            metrics["tn"] = tn

            clean_mask = ~y_att
            if clean_mask.any() and "y_true" in df.columns and df["y_true"].notna().all():
                y_tc = df.loc[clean_mask, "y_true"].values
                metrics["m1_clean_rmse"] = float(np.sqrt(np.mean((df.loc[clean_mask, "soh_m1"].values - y_tc) ** 2)))
                metrics["m2_clean_rmse"] = float(np.sqrt(np.mean((df.loc[clean_mask, "soh_m2"].values - y_tc) ** 2)))
                metrics["m3_clean_rmse"] = float(np.sqrt(np.mean((df.loc[clean_mask, "soh_m3"].values - y_tc) ** 2)))

        return df, metrics


if TORCH_AVAILABLE:

    class PINNLoss(nn.Module):
        """Physics-Informed Loss Function for Model M3 Hybrid Training.

        Combines:
        1. Heteroscedastic Gaussian NLL loss for SOH prediction.
        2. Mean squared error on residual prediction r_B vs true r_A = y - y_M1.
        3. Regularization on Physical Consistency Oracle violations.
        """

        def __init__(
            self,
            lambda_res: float = 1.0,
            lambda_phys: float = 0.5,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.lambda_res = lambda_res
            self.lambda_phys = lambda_phys
            self.eps = eps

        def forward(
            self,
            soh_pred: torch.Tensor,
            residual_pred: torch.Tensor,
            sigma_pred: torch.Tensor,
            soh_target: torch.Tensor,
            residual_target: Optional[torch.Tensor] = None,
            oracle_penalty: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            var = torch.clamp(sigma_pred**2, min=self.eps)
            nll_loss = 0.5 * (((soh_target - soh_pred) ** 2) / var + torch.log(var)).mean()

            total_loss = nll_loss

            if residual_target is not None:
                res_loss = F.mse_loss(residual_pred, residual_target)
                total_loss = total_loss + self.lambda_res * res_loss

            if oracle_penalty is not None:
                total_loss = total_loss + self.lambda_phys * oracle_penalty.mean()

            return total_loss

else:

    class PINNLoss:  # type: ignore
        pass


__all__ = [
    "ArbitrationResult",
    "M3HybridFusion",
    "PINNLoss",
    "CUSUMDetector",
]
