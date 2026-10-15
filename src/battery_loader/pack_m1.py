"""Pack-level physical invariants for series strings (M1 extension).

A production pack wires N cell groups in series. Each cell voltage is read by a
multichannel monitoring IC, the pack (DC-link) voltage by an independent sensor,
and the whole string shares one current sensor. That topology gives two
invariants a single-cell model cannot use:

1. String sum:   V_pack[k] = sum_i V_cell,i[k] + I[k] * R_busbar
   A tampered cell channel breaks the sum by exactly its offset, and the cell
   whose deviation from its neighbours cancels the residual is the corrupted one.
   If the sum breaks but no cell explains it, the pack voltage sensor is suspect.

2. Shared current: every cell sees the same current, so a gain error k in the
   one current sensor scales every cell's apparent pulse impedance |dV/dI| by the
   same factor 1/k. Genuine aging raises resistance cell by cell and slowly; a
   sudden common-mode shift with low cross-cell spread isolates the current sensor.

Sign convention follows `M1Model.predict_voltage`: V = OCV + I*R, discharge I < 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .diagnosis_m5 import FaultOrigin
from .physics_m1 import ECMParams, M1Model, pulse_impedance


@dataclass
class PackTopology:
    """Series-string layout. Cell groups of n_parallel cells are treated as one cell."""

    n_series: int = 96
    n_parallel: int = 1
    busbar_r_ohm: float = 0.0  # total inter-cell busbar / connector resistance


@dataclass
class PackConsistencyReport:
    """Result of the pack-level invariant checks over one window."""

    string_sum_residual_v: float      # median(V_pack - sum V_cell - I*R_bus)
    string_sum_violated: bool
    cell_offsets_mv: np.ndarray       # per-cell median deviation from the cross-cell median
    suspect_cells: List[int]          # cells whose offsets explain the string-sum residual
    impedance_ratios: np.ndarray      # per-cell pulse |dV/dI| / reference resistance
    common_impedance_ratio: float     # median of impedance_ratios (nan without pulses)
    impedance_spread: float           # robust relative spread of impedance_ratios
    current_sensor_suspect: bool
    outlier_cells: List[int]          # cells far from neighbours with the string sum intact
    origin: FaultOrigin
    detail: str
    findings: List[str] = field(default_factory=list)


def calibrate_pulse_impedance(cell_voltages: np.ndarray, pack_current: np.ndarray,
                              min_step_a: float = 0.5) -> np.ndarray:
    """Per-cell pulse impedance |dV/dI| from a trusted calibration window.

    Use the result as ``r_ref`` in `evaluate_pack_consistency`; refresh it at each
    service / trusted calibration so slow genuine aging is absorbed into the reference.
    """
    v = np.asarray(cell_voltages, dtype="float64")
    return np.array([pulse_impedance(v[:, c], pack_current, min_step_a) for c in range(v.shape[1])])


def _mad(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def evaluate_pack_consistency(
    cell_voltages: np.ndarray,
    pack_voltage: np.ndarray,
    pack_current: np.ndarray,
    r_ref: float | Sequence[float],
    topology: Optional[PackTopology] = None,
    tol_sum_v: float = 0.05,
    outlier_k: float = 5.0,
    confirm_k: float = 3.0,
    min_outlier_mv: float = 25.0,
    impedance_low: float = 0.87,
    impedance_high: float = 1.15,
    max_common_spread: float = 0.10,
    min_step_a: float = 0.5,
) -> PackConsistencyReport:
    """Check the string-sum and shared-current invariants for one telemetry window.

    Parameters
    ----------
    cell_voltages : (T, N) array of measured cell (group) voltages [V].
    pack_voltage : (T,) independently measured pack / DC-link voltage [V].
    pack_current : (T,) string current from the shared sensor [A].
    r_ref : reference pulse impedance per cell [Ohm] (scalar or length N), measured
        the same way on a trusted window, i.e. from `calibrate_pulse_impedance`. Raw
        ECM R0 is not a valid reference because a one-sample pulse also captures part
        of the RC polarisation.
    tol_sum_v : string-sum residual tolerance [V]; must exceed the combined sensor
        error of the pack voltage measurement and N cell channels.
    outlier_k, min_outlier_mv : a cell is a voltage outlier when its offset is more
        than outlier_k robust sigmas and min_outlier_mv away from the cross-cell median.
    confirm_k : lower gate used once the string sum is already violated. The sum has
        then shown that an offset of known sign and size exists, so a weaker per-cell
        deviation is enough to name the cell that carries it.
    impedance_low, impedance_high : common-mode impedance ratio band. Below the low
        bound the current sensor over-reports (aging cannot lower resistance); above
        the high bound with low spread it under-reports.
    max_common_spread : maximum robust relative spread of per-cell ratios for a shift
        to count as common-mode (i.e. caused by the shared sensor, not by cells).
    """
    topology = topology or PackTopology(n_series=cell_voltages.shape[1])
    v_cells = np.asarray(cell_voltages, dtype="float64")
    v_pack = np.asarray(pack_voltage, dtype="float64")
    i = np.asarray(pack_current, dtype="float64")
    n_cells = v_cells.shape[1]
    findings: List[str] = []

    # 1. String-sum invariant
    residual_t = v_pack - v_cells.sum(axis=1) - i * topology.busbar_r_ohm
    residual = float(np.median(residual_t))
    sum_violated = abs(residual) > tol_sum_v

    # Per-cell offset from the instantaneous cross-cell median (robust to SOC drift)
    dev_t = v_cells - np.median(v_cells, axis=1, keepdims=True)
    offsets = np.median(dev_t, axis=0)
    centre = float(np.median(offsets))
    spread = max(_mad(offsets), 1e-4)
    far = np.abs(offsets - centre)
    is_outlier = (far > outlier_k * spread) & (far * 1000.0 > min_outlier_mv)
    candidates = [int(c) for c in np.argsort(-far) if is_outlier[c]]
    confirm = [int(c) for c in np.argsort(-far) if far[c] > confirm_k * spread]

    suspect: List[int] = []
    outliers: List[int] = []
    if sum_violated:
        # Greedily add the outlier cells that move the residual towards zero. A cell
        # channel reading +d too high makes sum V_cell too high and the residual -d.
        remaining = residual
        for c in confirm:
            d = float(offsets[c] - centre)
            if np.sign(d) == -np.sign(remaining) and abs(remaining + d) < abs(remaining):
                suspect.append(c)
                remaining += d
            if abs(remaining) <= tol_sum_v:
                break
        explained = abs(remaining) <= max(tol_sum_v, 0.5 * abs(residual))
        if suspect and explained:
            findings.append(
                f"cell channel(s) {suspect} offset by "
                f"{', '.join(f'{(offsets[c] - centre) * 1000:+.0f} mV' for c in suspect)}; "
                f"string-sum residual {residual * 1000:+.0f} mV"
            )
        else:
            suspect = []
            findings.append(
                f"string-sum residual {residual * 1000:+.0f} mV not explained by any cell: "
                "pack voltage sensor suspect"
            )
    else:
        outliers = candidates
        if outliers:
            findings.append(
                f"cell(s) {outliers} deviate from neighbours with the string sum intact: "
                "genuine cell imbalance / weak cell"
            )

    # 2. Shared-current invariant
    r_ref_arr = np.broadcast_to(np.asarray(r_ref, dtype="float64"), (n_cells,))
    ratios = np.array(
        [pulse_impedance(v_cells[:, c], i, min_step_a=min_step_a) / max(r_ref_arr[c], 1e-9)
         for c in range(n_cells)]
    )
    finite = ratios[np.isfinite(ratios)]
    if finite.size:
        common = float(np.median(finite))
        rel_spread = _mad(finite) / max(abs(common), 1e-9)
    else:
        common, rel_spread = float("nan"), float("nan")
    current_suspect = bool(
        finite.size
        and (common < impedance_low or (common > impedance_high and rel_spread < max_common_spread))
    )
    if current_suspect:
        findings.append(
            f"all cells' pulse impedance shifted together by x{common:.2f} "
            f"(spread {rel_spread:.1%}): shared current sensor gain error ~x{1 / common:.2f}"
        )

    # Primary origin
    if sum_violated:
        origin = FaultOrigin.SENSOR_VOLTAGE
        detail = "CELL_VOLTAGE_CHANNEL" if suspect else "PACK_VOLTAGE_SENSOR"
    elif current_suspect:
        origin = FaultOrigin.SENSOR_CURRENT
        detail = "CURRENT_SENSOR"
    elif outliers:
        origin = FaultOrigin.CELL_INTERNAL
        detail = "CELL_IMBALANCE"
    else:
        origin = FaultOrigin.NORMAL
        detail = "NORMAL"

    return PackConsistencyReport(
        string_sum_residual_v=round(residual, 5),
        string_sum_violated=sum_violated,
        cell_offsets_mv=np.round((offsets - centre) * 1000.0, 2),
        suspect_cells=suspect,
        impedance_ratios=np.round(ratios, 4),
        common_impedance_ratio=round(common, 4) if np.isfinite(common) else common,
        impedance_spread=round(rel_spread, 4) if np.isfinite(rel_spread) else rel_spread,
        current_sensor_suspect=current_suspect,
        outlier_cells=outliers,
        origin=origin,
        detail=detail,
        findings=findings,
    )


@dataclass
class SimulatedPack:
    """Synthetic series-string telemetry with ground truth."""

    time_s: np.ndarray
    current_a: np.ndarray          # true string current
    cell_voltages: np.ndarray      # (T, N) true cell terminal voltages
    pack_voltage: np.ndarray       # true pack terminal voltage
    cell_r0: np.ndarray            # true per-cell ohmic resistance
    cell_capacity_ah: np.ndarray
    cell_soc0: np.ndarray


def simulate_pack(
    topology: Optional[PackTopology] = None,
    ecm: Optional[ECMParams] = None,
    n_steps: int = 600,
    dt_s: float = 1.0,
    capacity_ah: float = 2.0,
    soc0: float = 0.6,
    soc_spread: float = 0.01,
    r0_spread: float = 0.05,
    capacity_spread: float = 0.02,
    current_profile: Optional[np.ndarray] = None,
    seed: int = 0,
) -> SimulatedPack:
    """Simulate a series string of 2RC cells with cell-to-cell manufacturing spread.

    Each cell gets its own SOC, R0 and capacity (relative spreads given as standard
    deviations) and is driven by the shared string current. The default current is a
    drive-like square wave of discharge pulses and regen steps.
    """
    topology = topology or PackTopology()
    ecm = ecm or ECMParams()
    rng = np.random.default_rng(seed)
    n = topology.n_series
    t = np.arange(n_steps) * dt_s
    if current_profile is None:
        base = np.where(np.sin(2 * np.pi * t / 60.0) > 0, -3.0, 0.0)
        regen = np.where(np.sin(2 * np.pi * t / 37.0) > 0.85, 1.5, 0.0)
        current = base + regen + rng.normal(0, 0.02, n_steps)
    else:
        current = np.asarray(current_profile, dtype="float64")

    r0 = ecm.r0 * (1.0 + r0_spread * rng.standard_normal(n)).clip(0.5, 2.0)
    cap = capacity_ah * (1.0 + capacity_spread * rng.standard_normal(n)).clip(0.5, 1.5)
    s0 = np.clip(soc0 + soc_spread * rng.standard_normal(n), 0.02, 0.98)

    v_cells = np.empty((n_steps, n))
    for c in range(n):
        cell_ecm = ECMParams(**{**ecm.__dict__, "r0": float(r0[c])})
        soc = np.clip(s0[c] + np.cumsum(current * dt_s) / 3600.0 / cap[c], 0.0, 1.0)
        v_cells[:, c] = M1Model(ecm=cell_ecm).predict_voltage(soc, current, t)
    v_pack = v_cells.sum(axis=1) + current * topology.busbar_r_ohm

    return SimulatedPack(t, current, v_cells, v_pack, r0, cap, s0)


__all__ = [
    "PackTopology",
    "PackConsistencyReport",
    "evaluate_pack_consistency",
    "calibrate_pulse_impedance",
    "SimulatedPack",
    "simulate_pack",
]
