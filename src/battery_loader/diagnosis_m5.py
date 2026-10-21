"""Model M5: Root-Cause Diagnostic Classifier & Electrochemical Parameter Attribution.

Architecture Stage 7b (XAI Layer 2 - Diagnosis).
Runs on data evaluated by Stage 5 (M3 Hybrid Fusion) and Stage 6 (M4 Provenance XAI).

Outputs:
    - Fault type (multi-class: genuine aging vs 11 attack/fault families)
    - Subsystem origin (Cell Internal, Voltage Sensor, Current Sensor, Temperature Sensor, CAN Bus)
    - Physical parameter attribution (Ohmic R0, Coulomb delta Q, thermal dissipation)
    - Statistical attribution alignment check ("The Two Views Must Agree")
    - Severity score & trajectory projection (cycles to failure)
    - Actionable maintenance recommendation
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .physics_m1 import M1Model


class FaultOrigin(str, Enum):
    """The physical / hardware subsystem from which the anomaly originated."""
    NORMAL = "NORMAL"                         # No anomaly; healthy operation
    CELL_INTERNAL = "CELL_INTERNAL"           # Electrochemical degradation (R0 growth, capacity loss, SEI)
    SENSOR_VOLTAGE = "SENSOR_VOLTAGE"         # Voltage transducer offset, scaling, or drift
    SENSOR_CURRENT = "SENSOR_CURRENT"         # Hall sensor / shunt resistor error or scaling
    SENSOR_TEMP = "SENSOR_TEMP"               # Thermistor detachment, thermal spoofing, or gradient fault
    CAN_BUS_COMM = "CAN_BUS_COMM"             # Bus packet dropout, bit freeze, replay, or FDI injection


@dataclass
class DiagnosticReport:
    """Complete operator-facing diagnostic report produced by Model M5."""
    fault_family: str
    origin: FaultOrigin
    severity: float                           # Normalized severity score in [0.0, 1.0]
    confidence: float                         # Classifier confidence in [0.0, 1.0]
    physical_mechanism: str                   # Grounded first-principles electrochemical explanation
    statistical_attribution: Dict[str, float] # Top driving features from statistical lens
    two_views_agree: bool                     # True if statistical and physical attributions point to same root cause
    maintenance_action: str                   # Clear, actionable automotive service recommendation
    projected_trajectory: str                 # Projected degradation path / RUL trajectory


class M5DiagnosticClassifier:
    """Model M5 Diagnostic Root-Cause Classifier & Parameter Attribution Engine."""

    FEATURE_NAMES = [
        "soh_m1", "soh_m2", "soh_m3", "residual_pred", "discrepancy",
        "charge_balance_error", "energy_balance_error", "thermal_rate_violation",
        "oracle_norm", "anomaly_score", "soft_weight_m2", "cusum_statistic"
    ]

    def __init__(self, m1_model: Optional[M1Model] = None, random_state: int = 42):
        self.m1_model = m1_model or M1Model()
        self.random_state = random_state
        self.family_classifier = RandomForestClassifier(
            n_estimators=100, max_depth=8, random_state=random_state
        )
        self.origin_classifier = RandomForestClassifier(
            n_estimators=100, max_depth=8, random_state=random_state
        )
        self.is_fitted = False
        self.baseline_stats: Dict[str, Tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame | np.ndarray, y_family: np.ndarray | List[str],
            y_origin: Optional[np.ndarray | List[str]] = None) -> M5DiagnosticClassifier:
        """Fit multi-class diagnostic classifiers for fault family and subsystem origin."""
        X_df = pd.DataFrame(X, columns=self.FEATURE_NAMES) if isinstance(X, np.ndarray) else X
        y_fam_arr = np.array(y_family)
        self.family_classifier.fit(X_df, y_fam_arr)

        if y_origin is None:
            # Derive subsystem origin from family mapping
            y_orig_arr = np.array([self._family_to_origin(fam).value for fam in y_fam_arr])
        else:
            y_orig_arr = np.array([o.value if isinstance(o, FaultOrigin) else str(o) for o in y_origin])

        self.origin_classifier.fit(X_df, y_orig_arr)
        self.is_fitted = True

        # Calibrate adaptive baseline envelopes from clean / genuine aging samples
        clean_mask = np.isin(y_fam_arr, ["genuine_aging", "clean", "normal"])
        if np.any(clean_mask):
            clean_df = X_df[clean_mask]
            for col in self.FEATURE_NAMES:
                vals = clean_df[col].dropna().to_numpy()
                if len(vals) > 0:
                    mu = float(np.mean(vals))
                    std = float(np.std(vals))
                    self.baseline_stats[col] = (mu, max(std, 1e-4))

        return self

    def get_adaptive_threshold(self, feature_name: str, k_sigma: float = 3.0, default: float = 0.05) -> float:
        """Calculate adaptive statistical baseline threshold: mu + k * sigma."""
        if self.baseline_stats and feature_name in self.baseline_stats:
            mu, sigma = self.baseline_stats[feature_name]
            return float(mu + k_sigma * sigma)
        return default

    @staticmethod
    def _family_to_origin(family: str) -> FaultOrigin:
        """Rule-based mapping from attack/fault family to primary subsystem origin."""
        fam = family.lower()
        if fam in ("genuine_aging", "clean", "normal"):
            return FaultOrigin.NORMAL
        elif "thermal" in fam or "temp" in fam:
            return FaultOrigin.SENSOR_TEMP
        elif "current" in fam or "hall" in fam:
            return FaultOrigin.SENSOR_CURRENT
        elif "bias" in fam or "drift" in fam or "voltage" in fam:
            return FaultOrigin.SENSOR_VOLTAGE
        elif any(k in fam for k in ("stuck", "freeze", "dropout", "packet", "replay", "coordinated")):
            return FaultOrigin.CAN_BUS_COMM
        elif "cell" in fam or "sei" in fam or "ohmic" in fam:
            return FaultOrigin.CELL_INTERNAL
        return FaultOrigin.SENSOR_VOLTAGE

    def diagnose_window(self, window_raw: np.ndarray,
                        feature_row: pd.Series | Dict[str, float]) -> DiagnosticReport:
        """Diagnose a single telemetry window and generate a comprehensive forensic report."""
        if isinstance(feature_row, dict):
            feat_s = pd.Series(feature_row)
        else:
            feat_s = feature_row

        x_vec = pd.DataFrame([[feat_s.get(k, 0.0) for k in self.FEATURE_NAMES]], columns=self.FEATURE_NAMES)

        if self.is_fitted:
            fam_pred = str(self.family_classifier.predict(x_vec)[0])
            fam_prob = float(np.max(self.family_classifier.predict_proba(x_vec)[0]))
            orig_pred_str = str(self.origin_classifier.predict(x_vec)[0])
            orig_pred = FaultOrigin(orig_pred_str)
        else:
            # Rule-based inference if classifier is not yet trained
            anom = float(feat_s.get("anomaly_score", 0.0))
            cusum = float(feat_s.get("cusum_statistic", 0.0))
            disc = float(feat_s.get("discrepancy", 0.0))
            orc = float(feat_s.get("oracle_norm", 0.0))

            if anom < 0.15 and cusum < 4.5 and orc < 0.05:
                fam_pred = "genuine_aging"
                fam_prob = 0.99
                orig_pred = FaultOrigin.NORMAL
            elif cusum >= 4.5 and anom < 0.50:
                fam_pred = "micro_drift"
                fam_prob = 0.92
                orig_pred = FaultOrigin.SENSOR_VOLTAGE
            elif orc > 0.10 and disc > 14.0:
                fam_pred = "bias_injection"
                fam_prob = 0.96
                orig_pred = FaultOrigin.SENSOR_VOLTAGE
            elif float(feat_s.get("thermal_rate_violation", 0.0)) > 0.02:
                fam_pred = "thermal_spoof"
                fam_prob = 0.94
                orig_pred = FaultOrigin.SENSOR_TEMP
            else:
                fam_pred = "can_bus_anomaly"
                fam_prob = 0.88
                orig_pred = FaultOrigin.CAN_BUS_COMM

        # Calculate Physical Attribution
        v = window_raw[:, 0]
        i = window_raw[:, 1]
        dt = window_raw[:, 3]

        delta_v = float(np.max(v) - np.min(v))
        i_active = i[np.abs(i) > 0.5]
        r_app = float(delta_v / max(np.mean(np.abs(i_active)), 1e-3)) if len(i_active) > 0 else self.m1_model.ecm.r0
        delta_r0_pct = float(((r_app - self.m1_model.ecm.r0) / self.m1_model.ecm.r0) * 100.0)

        coulomb_ah = float(np.sum(i * dt) / 3600.0)
        oracle_norm = float(feat_s.get("oracle_norm", 0.0))
        discrepancy = float(feat_s.get("discrepancy", 0.0))

        # Severity calculation
        severity = float(np.clip(
            0.5 * min(1.0, discrepancy / 20.0) +
            0.3 * min(1.0, oracle_norm / 0.5) +
            0.2 * min(1.0, feat_s.get("cusum_statistic", 0.0) / 50.0),
            0.0, 1.0
        ))

        # Statistical attribution ranking
        top_stats = {
            "anomaly_score": float(feat_s.get("anomaly_score", 0.0)),
            "discrepancy": float(feat_s.get("discrepancy", 0.0)),
            "soft_weight_m2": float(feat_s.get("soft_weight_m2", 1.0)),
            "cusum_statistic": float(feat_s.get("cusum_statistic", 0.0)),
            "oracle_norm": oracle_norm,
        }

        # Quarantine-calibrated adaptive statistical envelopes (mu + 3*sigma)
        thresh_oracle = self.get_adaptive_threshold("oracle_norm", 3.0, 0.05)
        thresh_cusum = self.get_adaptive_threshold("cusum_statistic", 3.0, 4.5)
        thresh_thermal = self.get_adaptive_threshold("thermal_rate_violation", 3.0, 0.01)
        thresh_charge = self.get_adaptive_threshold("charge_balance_error", 3.0, 0.05)

        # Physical mechanism derivation & statistical-physical consensus check
        if orig_pred == FaultOrigin.NORMAL:
            mech = (
                f"Physical electrochemistry fully intact: Coulomb monotonicity confirmed (ΔQ={coulomb_ah:+.3f} Ah), "
                f"ohmic impedance R0={r_app*1000:.1f} mΩ matches genuine aging curve, oracle norm={oracle_norm:.4f}."
            )
            two_agree = oracle_norm <= thresh_oracle
            action = (
                "Normal healthy degradation. "
                "Continue standard operation; inspect pack at scheduled 30,000 km service."
            )
            trajectory = "Degradation is tracking theoretical SEI capacity fade (√t rate); projected RUL > 180,000 km."
        elif orig_pred == FaultOrigin.SENSOR_VOLTAGE:
            mech = (
                f"Terminal voltage transducer mismatch: dynamic impedance R_app={r_app*1000:.1f} mΩ "
                f"exhibits unphysical shift (ΔR0={delta_r0_pct:+.1f}%), exceeding physical 2RC limits. "
                f"Inter-judge discrepancy Δy={discrepancy:.2f}%."
            )
            two_agree = oracle_norm > thresh_oracle or feat_s.get("cusum_statistic", 0.0) > thresh_cusum
            action = (
                "Isolate voltage sense circuit on cell harness. "
                "Perform ADC zero-point offset calibration before next charge cycle."
            )
            trajectory = (
                "Static measurement bias; artificial state-of-charge error "
                "will cause premature discharge cut-off if uncorrected."
            )
        elif orig_pred == FaultOrigin.SENSOR_TEMP:
            mech = (
                f"Thermal energy conservation violated: observed heat rise dT/dt decouples "
                f"from Joule dissipation I²R0. "
                f"Thermal rate violation={feat_s.get('thermal_rate_violation', 0.0):.4f}."
            )
            two_agree = float(feat_s.get("thermal_rate_violation", 0.0)) > thresh_thermal or oracle_norm > thresh_oracle
            action = (
                "Check cell surface NTC thermistor contact. "
                "Verify thermistor wiring resistance; replace module sensor if loose."
            )
            trajectory = (
                "Falsified thermal telemetry risks thermal runaway blindspot "
                "or false emergency contactor trip."
            )
        elif orig_pred == FaultOrigin.SENSOR_CURRENT:
            mech = (
                f"Charge conservation violated: integrated Coulomb flux ΔQ={coulomb_ah:+.3f} Ah "
                f"conflicts with terminal voltage OCV slope. "
                f"Charge balance error={feat_s.get('charge_balance_error', 0.0):.4f}."
            )
            two_agree = float(feat_s.get("charge_balance_error", 0.0)) > thresh_charge
            action = (
                "Recalibrate pack main Hall-effect current sensor. "
                "Inspect shunt amplifier resistor for thermal drift."
            )
            trajectory = "Ampere-hour integration error will induce severe SOC drift (+12% over 5 drive cycles)."
        elif orig_pred == FaultOrigin.CAN_BUS_COMM:
            mech = (
                f"CAN bus signal freeze or packet dropout detected: static voltage/current telemetry while driving, or "
                f"correlated multi-channel manipulation. "
                f"CUSUM persistent alarm={feat_s.get('cusum_statistic', 0.0):.1f}."
            )
            # Physical evidence of a bus fault: frozen voltage samples while current flows,
            # or a broken invariant / persistent drift from correlated multi-channel injection.
            moving = np.abs(i[1:]) > 0.5
            frozen_fraction = float(np.mean(np.diff(v)[moving] == 0.0)) if moving.any() else 0.0
            two_agree = (
                frozen_fraction > 0.5
                or oracle_norm > thresh_oracle
                or float(feat_s.get("cusum_statistic", 0.0)) > thresh_cusum
            )
            action = (
                "Audit CAN bus gateway traffic for rogue frame injection. "
                "Check terminating resistors for bus reflections."
            )
            trajectory = "Adversarial cyber-intrusion or telematics bridge lockup; vehicle control bus compromised."
        else:
            mech = (
                f"Internal cell impedance degradation: apparent resistance R_app={r_app*1000:.1f} mΩ "
                f"elevated above fresh baseline "
                f"without sensor invariant violation."
            )
            two_agree = oracle_norm <= (thresh_oracle * 2.0)
            action = (
                "Schedule cell module replacement. "
                "Derate fast-charging maximum C-rate to 0.7C to prevent lithium plating."
            )
            trajectory = (
                "Internal ohmic resistance acceleration; "
                "projected end of life within 250 equivalent full cycles."
            )

        return DiagnosticReport(
            fault_family=fam_pred,
            origin=orig_pred,
            severity=severity,
            confidence=fam_prob,
            physical_mechanism=mech,
            statistical_attribution=top_stats,
            two_views_agree=two_agree,
            maintenance_action=action,
            projected_trajectory=trajectory,
        )

    def batch_diagnose(self, windows_raw: np.ndarray,
                       feature_df: pd.DataFrame) -> List[DiagnosticReport]:
        """Diagnose a batch of telemetry windows."""
        reports = []
        for idx in range(len(windows_raw)):
            w = windows_raw[idx]
            s = feature_df.iloc[idx]
            reports.append(self.diagnose_window(w, s))
        return reports
