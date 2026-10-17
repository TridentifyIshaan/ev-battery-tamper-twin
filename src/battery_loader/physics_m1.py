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
    # Optional fitted LFP OCV polynomial (descending order). None uses the analytic
    # two-phase plateau curve in `lfp_ocv`, which a 7th-order polynomial cannot
    # represent well because of the sharp knees at both ends.
    lfp_poly: tuple[float, ...] | None = None

    @property
    def is_lfp(self) -> bool:
        return self.chemistry.upper() == "LFP"

    def ocv(self, soc: np.ndarray | float) -> np.ndarray | float:
        """Evaluate Open-Circuit Voltage from SOC [0, 1] tailored to cell chemistry."""
        s = np.clip(soc, 0.0, 1.0)
        if self.is_lfp:
            return np.polyval(self.lfp_poly, s) if self.lfp_poly is not None else lfp_ocv(s)
        return np.polyval(self.ocv_poly, s)

    def ocv_slope(self, soc: np.ndarray | float) -> np.ndarray | float:
        """dOCV/dSOC in V per unit SOC (central difference)."""
        h = 1e-3
        s = np.clip(soc, h, 1.0 - h)
        return (self.ocv(s + h) - self.ocv(s - h)) / (2.0 * h)

    def plateau_soc_range(self, slope_threshold: float = 0.15) -> tuple[float, float] | None:
        """SOC interval between the two knees of a flat OCV plateau.

        Spans from the first to the last SOC where |dOCV/dSOC| < slope_threshold V/SOC,
        so short phase-transition steps inside the plateau (LFP ~62 % SOC) stay
        included. Inside this interval terminal voltage carries almost no SOC
        information, so OCV-based charge checks are unobservable. Returns None if the
        curve has no plateau (e.g. NMC).
        """
        grid = np.linspace(0.0, 1.0, 1001)
        flat = np.flatnonzero(np.abs(self.ocv_slope(grid)) < slope_threshold)
        if flat.size == 0 or grid[flat[-1]] - grid[flat[0]] < 0.1:
            return None
        return float(grid[flat[0]]), float(grid[flat[-1]])


def lfp_ocv(soc: np.ndarray | float) -> np.ndarray | float:
    """Analytic LiFePO4 open-circuit voltage curve.

    Steep lithiation knee below ~10 % SOC (~2.7 V at empty), a nearly flat two-phase
    plateau from ~20 % to ~80 % SOC (3.26-3.32 V, with the small phase step near
    62 %), and a steep rise to ~3.55 V at full charge. Monotonic in SOC.
    """
    s = np.clip(soc, 0.0, 1.0)
    return (
        3.29
        + 0.05 * (s - 0.5)
        + 0.015 * np.tanh((s - 0.62) / 0.02)
        - 0.55 * np.exp(-s / 0.035)
        + 0.25 * np.exp(-(1.0 - s) / 0.03)
    )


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
    # Optional per-dataset oracle limits calibrated on clean trusted windows, passed to
    # evaluate_m1_consistency: keys "charge", "thermal", "energy" (tolerances),
    # "v_ceiling" (V), "min_impedance_ratio", "thermal_ratio_lo"/"thermal_ratio_hi"
    # (LFP plateau checks). Empty = the built-in defaults.
    oracle_tolerances: dict = field(default_factory=dict)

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
        tol = self.oracle_tolerances or {}
        kwargs = {f"tol_{k}": float(v) for k, v in tol.items() if k in ("charge", "thermal", "energy")}
        if "v_ceiling" in tol:
            kwargs["v_ceiling"] = float(tol["v_ceiling"])
        if "min_impedance_ratio" in tol:
            kwargs["min_impedance_ratio"] = float(tol["min_impedance_ratio"])
        if "thermal_ratio_lo" in tol and "thermal_ratio_hi" in tol:
            kwargs["thermal_ratio_band"] = (float(tol["thermal_ratio_lo"]), float(tol["thermal_ratio_hi"]))
        return evaluate_m1_consistency(df, self, **kwargs)


@dataclass
class ConsistencyVector:
    """The M1 physical consistency vector (input to M4 Provenance XAI)."""
    charge_balance_error: float     # Inconsistency between Coulomb counting and OCV endpoints
    energy_balance_error: float     # Power integral vs stored + dissipated energy
    thermal_rate_violation: float   # Excess temperature slope above physical inertia bound
    monotonicity_violation: float   # Unphysical capacity increase
    is_consistent: bool             # True if all physical checks hold within tolerances
    # Plateau-aware fields (LFP). On the flat OCV plateau the charge-balance check
    # is unobservable and the two current-sensitive checks below replace it.
    ocv_observable: bool = True     # False when the window sits on the OCV plateau
    impedance_ratio: float = float("nan")       # pulse |dV/dI| / reference R0 (nan: no pulses)
    thermal_current_ratio: float = float("nan")  # measured I^2 R heat / heat implied by temperature


def pulse_impedance(v: np.ndarray, i: np.ndarray, min_step_a: float = 0.5) -> float:
    """Apparent internal resistance from current steps: median |dV / dI| over |dI| > min_step_a.

    Stays observable on the LFP plateau, where OCV is flat but ohmic drop is not.
    Returns nan if the window has no current step large enough.
    """
    di = np.diff(i)
    dv = np.diff(v)
    mask = np.isfinite(di) & np.isfinite(dv) & (np.abs(di) > min_step_a)
    if not mask.any():
        return float("nan")
    return float(np.median(np.abs(dv[mask] / di[mask])))


def thermal_current_ratio(i: np.ndarray, temp: np.ndarray, dt: np.ndarray,
                          r_ohm: float, model: "M1Model",
                          min_rise_c: float = 0.2,
                          t_ambient: float | None = None) -> float:
    """Ratio of reported Joule heat (sum I^2 R dt) to the heat implied by the thermistor.

    Heat implied by temperature: mc * dT_total + hA * sum((T - T_amb) dt). Under a
    current-sensor gain error k with R taken from pulse impedance (which scales as
    1/k), the ratio scales as k, so it checks current magnitude independently of
    voltage. Returns nan when the temperature rise is too small to be informative.

    Ambient temperature is rarely known per window, so by default the window's first
    temperature sample is used (assumes the window starts near thermal equilibrium).
    """
    if temp is None or len(temp) < 3 or not np.isfinite(temp).all():
        return float("nan")
    rise = float(temp[-1] - temp[0])
    if abs(rise) < min_rise_c or not np.isfinite(r_ohm):
        return float("nan")
    q_reported = float(np.sum((i[:-1] ** 2) * r_ohm * dt))
    q_thermal = model.thermal.mc * rise + model.thermal.hA * float(
        np.sum((temp[:-1] - (temp[0] if t_ambient is None else t_ambient)) * dt)
    )
    if q_thermal <= 0:
        return float("nan")
    return q_reported / q_thermal


def evaluate_m1_consistency(df: pd.DataFrame, model: M1Model,
                            tol_charge: float = 0.15,
                            tol_thermal: float = 0.035,
                            tol_energy: float = 0.15,
                            plateau_aware: bool = True,
                            nominal_capacity_ah: float = 2.0,
                            min_impedance_ratio: float = 0.85,
                            thermal_ratio_band: tuple[float, float] = (0.4, 2.5),
                            min_step_a: float = 0.5,
                            v_ceiling: float | None = None) -> ConsistencyVector:
    """Evaluate physical constraints over a window.

    With ``plateau_aware`` (default) and an OCV curve that has a flat plateau (LFP),
    windows whose estimated OCV lies on the plateau skip the OCV-based charge-balance
    check, which has no observability there, and instead require:

    * pulse impedance |dV/dI| >= ``min_impedance_ratio`` x R0 (genuine aging only
      raises resistance, so a large drop means the current channel is over-reporting);
    * reported Joule heat / temperature-implied heat inside ``thermal_ratio_band``.

    ``plateau_aware=False`` reproduces the legacy linear charge-balance check for
    every chemistry. NMC behaviour is identical either way.
    """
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

    # Plateau-aware observability (LFP): estimate OCV = V - I*R0 (sign convention of
    # predict_voltage) and test whether it lies inside the plateau voltage band.
    ocv_observable = True
    impedance_ratio = float("nan")
    thermal_ratio = float("nan")
    plateau = model.ecm.plateau_soc_range() if plateau_aware else None
    if plateau is not None:
        ocv_est = float(np.nanmedian(v - i * model.ecm.r0))
        lo_v = float(model.ecm.ocv(plateau[0])) - 0.02
        hi_v = float(model.ecm.ocv(plateau[1])) + 0.02
        if lo_v <= ocv_est <= hi_v:
            ocv_observable = False
        else:
            # Off the plateau: use the local OCV slope instead of the NMC-tuned 0.8 V/SOC
            soc_grid = np.linspace(0.0, 1.0, 1001)
            soc_est = float(soc_grid[np.argmin(np.abs(model.ecm.ocv(soc_grid) - ocv_est))])
            slope = float(model.ecm.ocv_slope(soc_est))
            ocv_start = float(v[0] - i[0] * model.ecm.r0)
            ocv_end = float(v[-1] - i[-1] * model.ecm.r0)
            expected = (ocv_end - ocv_start) / max(abs(slope), 1e-3) * np.sign(slope) * nominal_capacity_ah
            charge_err = float(abs(delta_q - expected))
        r_pulse = pulse_impedance(v, i, min_step_a=min_step_a)
        impedance_ratio = r_pulse / max(model.ecm.r0, 1e-6)
        if "temperature_C" in df.columns:
            thermal_ratio = thermal_current_ratio(
                i, df["temperature_C"].to_numpy(dtype="float64"), valid_dt, r_pulse, model
            )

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
    # (default NMC 4.01 V, LFP 3.45 V). Only discharge rows are checked; datasets
    # disagree on the current sign, so discharge is the sign under which voltage falls.
    chem = getattr(model.ecm, "chemistry", "NMC").upper()
    if v_ceiling is None:
        v_ceiling = 3.45 if chem == "LFP" else 4.01
    pos, neg = i > 0.5, i < -0.5
    dv_all = np.diff(v, prepend=v[0])
    if pos.any() and neg.any() and np.nanmean(dv_all[pos]) < np.nanmean(dv_all[neg]):
        dis_rows = pos
    else:
        dis_rows = neg                      # canonical: positive current = charge
    is_v_oob = bool(dis_rows.any() and float(np.nanmax(v[dis_rows])) > v_ceiling)

    if ocv_observable:
        charge_ok = charge_err < tol_charge
    else:
        impedance_ok = not np.isfinite(impedance_ratio) or impedance_ratio >= min_impedance_ratio
        thermal_ok = not np.isfinite(thermal_ratio) or (
            thermal_ratio_band[0] <= thermal_ratio <= thermal_ratio_band[1]
        )
        charge_ok = impedance_ok and thermal_ok

    is_consistent = (
        charge_ok and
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
        ocv_observable=ocv_observable,
        impedance_ratio=round(float(impedance_ratio), 4) if np.isfinite(impedance_ratio) else float("nan"),
        thermal_current_ratio=round(float(thermal_ratio), 4) if np.isfinite(thermal_ratio) else float("nan"),
    )


__all__ = [
    "ECMParams",
    "ThermalParams",
    "KineticsParams",
    "M1Model",
    "ConsistencyVector",
    "evaluate_m1_consistency",
    "lfp_ocv",
    "pulse_impedance",
    "thermal_current_ratio",
]
