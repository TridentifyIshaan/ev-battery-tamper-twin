"""Physics + Chemistry Informed Model (M1).

Implements the independent trust anchor:
- M1a: 2RC Thévenin Equivalent Circuit Model (ECM) + OCV(SOC) characterisation
- M1b: Lumped-capacitance thermal energy balance
- M1c: Chemical degradation kinetics (SEI calendar growth + Arrhenius temperature acceleration)
- Consistency Oracle: evaluates physical self-consistency across charge, energy, heat, and monotonicity
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

#: Standard universal gas constant (J / (mol * K))
R_GAS = 8.314462618


@dataclass
class ECMParams:
    """Parameters for 2RC Thévenin Equivalent Circuit Model."""
    r0: float = 0.025        # Ohmic internal resistance [Ohm]
    r1: float = 0.015        # Charge-transfer resistance [Ohm]
    c1: float = 1200.0       # Electrochemical double-layer capacitance [Farads]
    r2: float = 0.020        # Diffusion resistance [Ohm]
    c2: float = 8000.0       # Diffusion capacitance [Farads]
    chemistry: str = "NMC"   # Cell chemistry family: 'NMC' or 'LFP'
    # 7th-order polynomial coefficients for OCV(SOC) in descending order: p7*s^7 + ... + p0
    ocv_poly: tuple[float, ...] = (
        -18.52, 65.48, -94.21, 69.83, -28.15, 6.22, 0.45, 3.12
    )
    # LFP dual-phase plateau OCV polynomial
    lfp_poly: tuple[float, ...] = (
        -1.2, 4.1, -5.3, 3.1, -0.8, 0.05, 0.02, 3.22
    )

    def ocv(self, soc: np.ndarray | float) -> np.ndarray | float:
        """Evaluate Open-Circuit Voltage from SOC [0, 1] tailored to cell chemistry."""
        s = np.clip(soc, 0.0, 1.0)
        poly = self.lfp_poly if self.chemistry.upper() == "LFP" else self.ocv_poly
        return np.polyval(poly, s)


@dataclass
class ThermalParams:
    """Parameters for Lumped-Capacitance Thermal Model."""
    mc: float = 45.0         # Lumped thermal mass * heat capacity [J / K] (~45 J/K for 18650)
    hA: float = 0.85         # Convective heat transfer coefficient * area [W / K]
    t_ambient: float = 25.0  # Ambient temperature [deg C]


@dataclass
class KineticsParams:
    """Parameters for SEI Growth and Arrhenius Kinetics."""
    ea_j_mol: float = 50000.0  # Activation energy [J / mol] (~50 kJ/mol for SEI)
    a_preexp: float = 1.2e5    # Arrhenius pre-exponential factor
    alpha_calendar: float = 0.00015  # Calendar SEI sqrt(t) coefficient
    beta_cycling: float = 0.00025    # Cycling loss coefficient per cycle


@dataclass
class M1Model:
    """The unified Physics + Chemistry Model (M1)."""
    ecm: ECMParams = field(default_factory=ECMParams)
    thermal: ThermalParams = field(default_factory=ThermalParams)
    kinetics: KineticsParams = field(default_factory=KineticsParams)

    def predict_voltage(self, soc: np.ndarray, current: np.ndarray,
                        time: np.ndarray) -> np.ndarray:
        """Predict terminal voltage via 2RC ECM.

        Vt = OCV(SOC) - I*R0 - V_RC1 - V_RC2
        """
        n = len(soc)
        v_pred = np.zeros(n, dtype="float64")
        if n == 0:
            return v_pred

        dt = np.diff(time, prepend=time[0])
        dt = np.where((dt <= 0) | np.isnan(dt) | (dt > 100.0), 1.0, dt)

        tau1 = max(self.ecm.r1 * self.ecm.c1, 1e-3)
        tau2 = max(self.ecm.r2 * self.ecm.c2, 1e-3)

        v_rc1 = 0.0
        v_rc2 = 0.0

        for k in range(n):
            i_k = current[k] if np.isfinite(current[k]) else 0.0
            dt_k = dt[k]

            # Exact discrete exponential update
            exp1 = np.exp(-dt_k / tau1)
            exp2 = np.exp(-dt_k / tau2)

            v_rc1 = v_rc1 * exp1 + self.ecm.r1 * (1.0 - exp1) * i_k
            v_rc2 = v_rc2 * exp2 + self.ecm.r2 * (1.0 - exp2) * i_k

            ocv_k = self.ecm.ocv(soc[k])
            v_pred[k] = ocv_k + i_k * self.ecm.r0 + v_rc1 + v_rc2

        return v_pred

    def predict_temperature(self, current: np.ndarray, time: np.ndarray,
                            t_init: float | None = None) -> np.ndarray:
        """Predict temperature trajectory via lumped energy balance:
        mc * dT/dt = I^2 * R0 - hA * (T - Tamb)
        """
        n = len(current)
        t_pred = np.zeros(n, dtype="float64")
        if n == 0:
            return t_pred

        dt = np.diff(time, prepend=time[0])
        dt = np.where((dt < 0) | np.isnan(dt) | (dt > 100.0), 1.0, dt)
        dt[0] = 0.0

        curr_t = self.thermal.t_ambient if t_init is None else float(t_init)
        mc = max(self.thermal.mc, 1.0)
        ha = max(self.thermal.hA, 0.01)
        tamb = self.thermal.t_ambient

        for k in range(n):
            i_k = current[k] if np.isfinite(current[k]) else 0.0
            dt_k = dt[k]

            # Joule heating + convection loss
            q_joule = (i_k ** 2) * self.ecm.r0
            q_diss = ha * (curr_t - tamb)
            dT = ((q_joule - q_diss) / mc) * dt_k
            curr_t += dT
            t_pred[k] = curr_t

        return t_pred

    def arrhenius_rate(self, temp_c: float | np.ndarray) -> float | np.ndarray:
        """Compute Arrhenius temperature acceleration factor k(T)."""
        temp_k = np.maximum(temp_c + 273.15, 100.0)
        return self.kinetics.a_preexp * np.exp(-self.kinetics.ea_j_mol / (R_GAS * temp_k))

    def evaluate_consistency(self, df: pd.DataFrame) -> ConsistencyVector:
        """Evaluate physical consistency constraints on a telemetry window."""
        return evaluate_m1_consistency(df, self)


@dataclass
class ConsistencyVector:
    """The M1 physical consistency vector (input to M4 Provenance XAI)."""
    charge_balance_error: float     # Inconsistency between Coulomb counting and OCV endpoints
    energy_balance_error: float     # Power integral vs stored + dissipated energy
    thermal_rate_violation: float   # Excess temperature slope above physical inertia bound
    monotonicity_violation: float   # Unphysical capacity increase
    is_consistent: bool             # True if all physical checks hold within tolerances


def evaluate_m1_consistency(df: pd.DataFrame, model: M1Model,
                            tol_charge: float = 0.15,
                            tol_thermal: float = 0.035,
                            tol_energy: float = 0.15) -> ConsistencyVector:
    """Evaluate physical constraints over a window."""
    n = len(df)
    if n < 5:
        return ConsistencyVector(0.0, 0.0, 0.0, 0.0, True)

    t = df["time_s"].to_numpy(dtype="float64")
    v = df["voltage_V"].to_numpy(dtype="float64")
    i = df["current_A"].to_numpy(dtype="float64")

    dt = np.diff(t)
    valid_dt = np.where((dt > 0) & (dt < 100.0), dt, 1.0)

    # 1. Charge balance constraint:
    # Coulomb integral must track terminal voltage change along OCV curve
    i_mid = 0.5 * (i[1:] + i[:-1])
    delta_q = np.sum(np.nan_to_num(i_mid * valid_dt)) / 3600.0  # Ah

    # Invert approximate linear OCV span (dV/dSOC ~ 0.8 V / 1.0 SOC)
    delta_v = v[-1] - v[0]
    expected_delta_q = (delta_v / 0.8) * 2.0  # scaled to 2 Ah nominal
    charge_err = float(np.abs(delta_q - expected_delta_q)) if np.isfinite(delta_v) else 0.0

    # 2. Thermal rate constraint:
    # Pack thermal mass mc limits max |dT/dt| <= (I^2 * R0) / mc + ambient drift
    thermal_violation = 0.0
    if "temperature_C" in df.columns and df["temperature_C"].notna().sum() > 2:
        temp = df["temperature_C"].to_numpy(dtype="float64")
        dtemp = np.abs(np.diff(temp))
        # Max thermal slope observed (deg C / s)
        max_slope = np.nanmax(dtemp / valid_dt) if len(valid_dt) else 0.0
        # Physical upper bound from max current Joule heating plus maximum ambient flux
        i_max = np.nanmax(np.abs(i)) if np.isfinite(i).any() else 2.0
        max_physical_slope = ((i_max ** 2) * model.ecm.r0 + 0.5) / model.thermal.mc
        thermal_violation = float(max(0.0, max_slope - max_physical_slope))

    # 3. Energy conservation residual:
    # In a physical cell, Joule loss cannot exceed total electrical throughput.
    # An abnormal current surge, short circuit, or spoofed telemetry causes excessive loss ratio.
    power = np.abs(v * i)
    energy_in = np.sum(np.nan_to_num(power[:-1] * valid_dt))
    joule_heat = np.sum(np.nan_to_num((i[:-1] ** 2) * model.ecm.r0 * valid_dt))
    energy_err = float(joule_heat / max(energy_in, 1.0)) if energy_in > 0 else 0.0

    # 4. Monotonicity violation:
    mono_violation = 0.0
    if "capacity_Ah" in df.columns and df["capacity_Ah"].notna().sum() > 5:
        cap = df["capacity_Ah"].dropna().to_numpy(dtype="float64")
        pos_jumps = np.diff(cap)
        # Charging can increase capacity, but during discharge (I < 0) capacity cannot increase
        dis_mask = i[1:len(cap)] < -0.1
        if dis_mask.any():
            invalid_jumps = np.maximum(0.0, pos_jumps[dis_mask[:len(pos_jumps)]])
            mono_violation = float(np.nanmax(invalid_jumps)) if len(invalid_jumps) else 0.0

    # 5. Sensor freeze / zero-impedance violation:
    # If current is dynamic but voltage variance is near zero, physical impedance is violated
    is_frozen = bool(np.std(i) > 0.5 and np.std(v) < 0.005)

    # 6. Physical voltage envelope constraint (chemistry-adaptive):
    # Cell terminal voltage under active discharge cannot exceed nominal OCV limit
    # NMC ceiling: 4.01 V, LFP ceiling: 3.45 V
    chem = getattr(model.ecm, "chemistry", "NMC").upper()
    v_ceiling = 3.45 if chem == "LFP" else 4.01
    v_max = float(np.nanmax(v)) if len(v) else 0.0
    is_v_oob = bool(v_max > v_ceiling and (i < -0.5).any())

    is_consistent = (
        charge_err < tol_charge and
        thermal_violation < tol_thermal and
        energy_err < tol_energy and
        mono_violation < 0.01 and
        not is_frozen and
        not is_v_oob
    )

    return ConsistencyVector(
        charge_balance_error=round(charge_err, 4),
        energy_balance_error=round(energy_err, 4),
        thermal_rate_violation=round(thermal_violation, 4),
        monotonicity_violation=round(mono_violation, 4),
        is_consistent=is_consistent,
    )


__all__ = [
    "ECMParams",
    "ThermalParams",
    "KineticsParams",
    "M1Model",
    "ConsistencyVector",
    "evaluate_m1_consistency",
]
