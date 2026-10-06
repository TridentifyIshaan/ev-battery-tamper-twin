"""Model M6: Physics-Constrained Repair & Self-Healing State Reconstruction.

Architecture Stage 7a (Physics-Constrained Repair).
When Stage 6 (Model M4 Provenance XAI) flags a channel as 'corrupted',
reconstruct the data using Model M1 as the un-hackable process model rather
than discarding it or relying on statistical imputation.

Core Principles:
    1. Why Not Statistical Imputation:
       An imputer learned from possibly-poisoned live data inherits the attacker's
       influence. Physics-based state reconstruction has no such vulnerability
       because its process model was calibrated offline on Tier T and frozen.
    2. Surviving Channel Coupling:
       Current and voltage strongly constrain each other through the 2RC ECM.
       Surviving current reconstructs terminal voltage; surviving voltage
       inverts the ECM to reconstruct current; current reconstructs temperature.
    3. The Non-Negotiable Flag:
       Repaired samples are permanently flagged (is_repaired = True). Repaired
       data never enters a training set, never becomes unverified ground truth,
       and is always displayed with a clear repair watermark.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .physics_m1 import ECMParams, KineticsParams, M1Model, ThermalParams


@dataclass
class RepairedTelemetry:
    """The output of Model M6 containing reconstructed data and audit metadata."""
    data: np.ndarray                         # Reconstructed window array (shape [N, 4]: V, I, T, dt)
    repaired_channel: str                    # Name of channel repaired ("voltage_V", "current_A", "temperature_C", or "none")
    corrupted_indices: np.ndarray            # Boolean mask where corruption was present (shape [N])
    is_repaired: np.ndarray                  # The Non-Negotiable permanent boolean repair flag (shape [N])
    reconstruction_method: str               # Algorithm used ("Forward_2RC_Thévenin_Observer", "Inverse_ECM_Observer", "Lumped_Thermal_Integrator")
    repair_rmse_vs_naive: Dict[str, float]   # Comparative benchmark metrics against naive interpolation


class M6PhysicsRepairEngine:
    """Model M6 Physics-Constrained Self-Healing State Reconstruction Engine."""

    def __init__(self, m1_model: Optional[M1Model] = None, nominal_capacity_ah: float = 2.0):
        self.m1_model = m1_model or M1Model()
        self.nominal_capacity_ah = nominal_capacity_ah

    def repair_voltage(self, window_corrupted: np.ndarray,
                       corrupted_mask: Optional[np.ndarray] = None,
                       soh_anchor: float = 90.0,
                       soc_init: float = 0.85) -> RepairedTelemetry:
        """Reconstruct corrupted terminal voltage using surviving current & temperature via 2RC ECM."""
        w = window_corrupted.copy()
        n = len(w)
        i = w[:, 1]
        temp = w[:, 2]
        dt = w[:, 3]
        time_arr = np.cumsum(dt)

        if corrupted_mask is None:
            # Detect abrupt jumps or outliers as corrupted
            diff_v = np.abs(np.diff(w[:, 0], prepend=w[0, 0]))
            corrupted_mask = diff_v > 0.05
            if not np.any(corrupted_mask):
                corrupted_mask = np.ones(n, dtype=bool)

        # Dynamic SOC tracking via Coulomb counting from surviving current
        coulomb_ah = np.cumsum(i * dt) / 3600.0
        c_usable = self.nominal_capacity_ah * (soh_anchor / 100.0)
        soc_series = np.clip(soc_init + coulomb_ah / c_usable, 0.05, 0.98)

        # Forward 2RC ECM prediction using frozen Model M1
        v_physics = self.m1_model.predict_voltage(soc_series, i, time_arr)

        valid_indices = np.where(~corrupted_mask)[0]
        corrupted_indices = np.where(corrupted_mask)[0]

        # Observer initial condition calibration: align with clean prefix if available
        if len(valid_indices) > 0 and len(corrupted_indices) > 0:
            pre_clean = valid_indices[valid_indices < corrupted_indices[0]]
            if len(pre_clean) > 0:
                v_offset = float(np.mean(w[pre_clean, 0] - v_physics[pre_clean]))
                v_physics = v_physics + v_offset
            elif len(valid_indices) > 0:
                v_offset = float(np.mean(w[valid_indices, 0] - v_physics[valid_indices]))
                v_physics = v_physics + v_offset

        # Compute Naive Interpolation for comparative baseline
        v_naive = w[:, 0].copy()

        if len(valid_indices) >= 2 and len(corrupted_indices) > 0:
            v_naive[corrupted_mask] = np.interp(
                corrupted_indices, valid_indices, w[valid_indices, 0]
            )
        else:
            v_naive[corrupted_mask] = np.mean(w[~corrupted_mask, 0]) if np.any(~corrupted_mask) else 3.8

        # Synthesize repaired window: keep clean samples, replace corrupted with physics reconstruction
        w_repaired = w.copy()
        w_repaired[corrupted_mask, 0] = v_physics[corrupted_mask]

        # The Non-Negotiable Flag
        is_repaired_flag = corrupted_mask.copy()

        metrics = {
            "physics_mean_correction_V": float(np.mean(np.abs(v_physics[corrupted_mask] - w[corrupted_mask, 0]))),
            "naive_mean_correction_V": float(np.mean(np.abs(v_naive[corrupted_mask] - w[corrupted_mask, 0]))),
        }

        return RepairedTelemetry(
            data=w_repaired,
            repaired_channel="voltage_V",
            corrupted_indices=corrupted_mask,
            is_repaired=is_repaired_flag,
            reconstruction_method="Forward_2RC_Thévenin_Observer",
            repair_rmse_vs_naive=metrics,
        )

    def repair_current(self, window_corrupted: np.ndarray,
                       corrupted_mask: Optional[np.ndarray] = None,
                       soh_anchor: float = 90.0,
                       soc_estimate: float = 0.85) -> RepairedTelemetry:
        """Reconstruct corrupted current using surviving terminal voltage and inverse 2RC ECM."""
        w = window_corrupted.copy()
        n = len(w)
        v = w[:, 0]
        dt = w[:, 3]

        if corrupted_mask is None:
            corrupted_mask = np.ones(n, dtype=bool)

        r0 = max(self.m1_model.ecm.r0, 1e-3)
        r1 = max(self.m1_model.ecm.r1, 1e-4)
        c1 = max(self.m1_model.ecm.c1, 1e-1)
        r2 = max(self.m1_model.ecm.r2, 1e-4)
        c2 = max(self.m1_model.ecm.c2, 1e-1)
        tau1 = max(r1 * c1, 1e-2)
        tau2 = max(r2 * c2, 1e-2)

        c_usable = self.nominal_capacity_ah * (soh_anchor / 100.0)

        # Dynamic Recursive 2RC State Observer
        # Tracks polarization overpotentials V_RC1[k], V_RC2[k] and dynamic SOC
        # Inverts terminal equation: V = OCV(SOC) + I*R0 + V_RC1 + V_RC2
        # => I[k] = (V[k] - OCV(SOC[k]) - V_RC1[k] - V_RC2[k]) / R0
        i_physics = np.zeros(n, dtype=np.float64)
        v_rc1 = 0.0
        v_rc2 = 0.0
        soc_curr = float(soc_estimate)

        for k in range(n):
            dt_k = float(dt[k])
            a1 = float(np.exp(-dt_k / tau1))
            a2 = float(np.exp(-dt_k / tau2))

            if k > 0:
                prev_i = i_physics[k - 1]
                v_rc1 = a1 * v_rc1 + r1 * (1.0 - a1) * prev_i
                v_rc2 = a2 * v_rc2 + r2 * (1.0 - a2) * prev_i
                soc_curr = float(np.clip(soc_curr + prev_i * dt_k / (c_usable * 3600.0), 0.05, 0.98))

            if corrupted_mask[k]:
                ocv_k = float(self.m1_model.ecm.ocv(soc_curr))
                i_k = (v[k] - ocv_k - v_rc1 - v_rc2) / r0
                i_physics[k] = float(np.clip(i_k, -15.0, 15.0))
            else:
                i_physics[k] = float(w[k, 1])

        # Naive interpolation baseline
        i_naive = w[:, 1].copy()
        valid_idx = np.where(~corrupted_mask)[0]
        if len(valid_idx) >= 2:
            i_naive[corrupted_mask] = np.interp(
                np.where(corrupted_mask)[0], valid_idx, w[valid_idx, 1]
            )
        else:
            i_naive[corrupted_mask] = 0.0

        w_repaired = w.copy()
        w_repaired[corrupted_mask, 1] = i_physics[corrupted_mask]
        is_repaired_flag = corrupted_mask.copy()

        metrics = {
            "physics_mean_correction_A": float(np.mean(np.abs(i_physics[corrupted_mask] - w[corrupted_mask, 1]))),
            "naive_mean_correction_A": float(np.mean(np.abs(i_naive[corrupted_mask] - w[corrupted_mask, 1]))),
        }

        return RepairedTelemetry(
            data=w_repaired,
            repaired_channel="current_A",
            corrupted_indices=corrupted_mask,
            is_repaired=is_repaired_flag,
            reconstruction_method="Inverse_ECM_Observer",
            repair_rmse_vs_naive=metrics,
        )

    def repair_temperature(self, window_corrupted: np.ndarray,
                           corrupted_mask: Optional[np.ndarray] = None,
                           t_init: float = 25.0) -> RepairedTelemetry:
        """Reconstruct corrupted cell temperature via lumped thermal energy conservation."""
        w = window_corrupted.copy()
        n = len(w)
        i = w[:, 1]
        dt = w[:, 3]
        time_arr = np.cumsum(dt)

        if corrupted_mask is None:
            corrupted_mask = np.ones(n, dtype=bool)

        # Forward thermal simulation from surviving current
        t_physics = self.m1_model.predict_temperature(i, time_arr, t_init=t_init)

        # Naive baseline
        t_naive = w[:, 2].copy()
        valid_idx = np.where(~corrupted_mask)[0]
        if len(valid_idx) >= 2:
            t_naive[corrupted_mask] = np.interp(
                np.where(corrupted_mask)[0], valid_idx, w[valid_idx, 2]
            )
        else:
            t_naive[corrupted_mask] = t_init

        w_repaired = w.copy()
        w_repaired[corrupted_mask, 2] = t_physics[corrupted_mask]
        is_repaired_flag = corrupted_mask.copy()

        metrics = {
            "physics_mean_correction_C": float(np.mean(np.abs(t_physics[corrupted_mask] - w[corrupted_mask, 2]))),
            "naive_mean_correction_C": float(np.mean(np.abs(t_naive[corrupted_mask] - w[corrupted_mask, 2]))),
        }

        return RepairedTelemetry(
            data=w_repaired,
            repaired_channel="temperature_C",
            corrupted_indices=corrupted_mask,
            is_repaired=is_repaired_flag,
            reconstruction_method="Lumped_Thermal_Integrator",
            repair_rmse_vs_naive=metrics,
        )

    def benchmark_repair_vs_ground_truth(self, window_clean: np.ndarray,
                                         corrupted_channel: str = "voltage_V",
                                         attack_type: str = "bias",
                                         attack_magnitude: float = 0.25) -> Dict[str, float]:
        """Empirically benchmark Physics Reconstruction vs Naive Interpolation against ground truth clean data."""
        w_clean = window_clean.copy()
        w_corrupted = window_clean.copy()
        n = len(w_clean)

        corrupted_mask = np.zeros(n, dtype=bool)
        corrupted_mask[n//4: 3*n//4] = True  # Corrupt middle 50% of window

        ch_idx = 0 if corrupted_channel == "voltage_V" else (1 if corrupted_channel == "current_A" else 2)

        if attack_type == "bias":
            w_corrupted[corrupted_mask, ch_idx] += attack_magnitude
        elif attack_type == "drift":
            drift_curve = attack_magnitude * np.sqrt(np.linspace(0, 1, np.sum(corrupted_mask)))
            w_corrupted[corrupted_mask, ch_idx] += drift_curve
        elif attack_type == "freeze":
            freeze_val = w_clean[n//4, ch_idx]
            w_corrupted[corrupted_mask, ch_idx] = freeze_val

        # Execute repairs
        if corrupted_channel == "voltage_V":
            res = self.repair_voltage(w_corrupted, corrupted_mask)
        elif corrupted_channel == "current_A":
            res = self.repair_current(w_corrupted, corrupted_mask)
        else:
            res = self.repair_temperature(w_corrupted, corrupted_mask)

        # Naive interpolation baseline
        valid_idx = np.where(~corrupted_mask)[0]
        interp_series = np.interp(np.arange(n), valid_idx, w_corrupted[valid_idx, ch_idx])

        # Evaluate Errors against True Ground Truth
        truth = w_clean[corrupted_mask, ch_idx]
        corrupted_vals = w_corrupted[corrupted_mask, ch_idx]
        physics_vals = res.data[corrupted_mask, ch_idx]
        naive_vals = interp_series[corrupted_mask]

        corrupted_rmse = float(np.sqrt(np.mean((corrupted_vals - truth) ** 2)))
        physics_rmse = float(np.sqrt(np.mean((physics_vals - truth) ** 2)))
        naive_rmse = float(np.sqrt(np.mean((naive_vals - truth) ** 2)))

        rmse_reduction_pct = float(max(0.0, (naive_rmse - physics_rmse) / max(naive_rmse, 1e-6)) * 100.0)

        return {
            "corrupted_channel": corrupted_channel,
            "attack_type": attack_type,
            "corrupted_rmse": corrupted_rmse,
            "naive_interp_rmse": naive_rmse,
            "physics_recon_rmse": physics_rmse,
            "rmse_reduction_pct": rmse_reduction_pct,
        }
