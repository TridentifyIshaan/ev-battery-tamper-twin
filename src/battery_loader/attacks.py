"""The attack simulator: turn clean Tier F telemetry into labelled corruption.

This is the research harness described in README.md Section 6 ("Tier F Attack & Sensor
Fault Simulator"). It is not part of the production system. Its only job is to
manufacture the labelled pairs M4 trains on: a window of real field telemetry,
and the same window with a physically-plausible falsification injected into it.

Three rules shape everything here.

**Only Tier F.** `inject` calls `assert_attackable` before touching a frame, so
a Tier T calibration cell raises rather than being corrupted. If M1 were
calibrated on data carrying our own injections, the M4 result would be
circular. See README.md Section 2 and Ref Docs/Academic_Defense_Guide.md Q3.

**Every attack is paired.** A corrupted window is emitted alongside the byte
identical clean window it came from, under a shared `pair_id`. Detection rate
against an unpaired corpus measures the detector plus whatever accidental
difference exists between the two sample populations; against a paired corpus
it measures the detector.

**Magnitude is recorded twice.** `magnitude` is dimensionless - multiples of
the channel's own robust spread over the whole cell, so a sweep means the same
thing on CALCE's 2 V drive-cycle swing as on XJTU's temperature channel. The
manifest also carries `delta_<channel>`, the largest absolute change actually
made, in volts / amps / degrees. Sweep on the first; report the second, because
"detected at magnitude 1.5" is not a sentence a reviewer can check.

What `magnitude` means, per family:

| Family        | `magnitude` is                                    |
|---------------|---------------------------------------------------|
| `bias`        | offset, in robust spreads                         |
| `ramp`        | final offset of a linear ramp, in robust spreads   |
| `drift`       | final offset of a sqrt-shaped ramp, in spreads    |
| `noise`       | standard deviation of added noise, in spreads     |
| `scaling`     | fractional gain error (0.02 = a 2 % gain error)   |
| `spoof`       | amplitude of the fabricated fault, in spreads     |
| `mask`        | fraction of the real deviation suppressed, 0..1   |
| `dropout`     | fraction of the window blanked, 0..1              |
| `stuck_at`    | fraction of the window frozen, 0..1               |
| `replay`      | unused - a replay has no magnitude                |
| `coordinated` | fractional gain applied coherently across V/I/T   |
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum

import numpy as np
import pandas as pd

from .loader import assert_attackable, list_cells, load_cell
from .schema import CANONICAL_COLUMNS, CellRef, TrustTier
from .sources import DataSource

#: The channels an attacker on the vehicle bus can actually touch. Capacity and
#: cycle index are computed downstream from these, not transmitted, so
#: corrupting them directly would model an adversary that does not exist.
ATTACKABLE_CHANNELS = ("voltage_V", "current_A", "temperature_C")

#: Datasets the simulator is allowed to run on. XJTU is here for Batch-5 only;
#: `tier_f_cells` filters the rest of it out by resolved per-cell tier.
TIER_F_DATASETS = ("CALCE_DYNAMIC", "NASA_RANDOM", "XJTU")


class AttackFamily(str, Enum):
    """The 11 attack and sensor fault families formulated in README.md Section 6.

    False Data Injection is three separate families here (`BIAS`, `RAMP`,
    `SCALING`) because they leave different temporal signatures and M4 is
    expected to tell them apart, and dropout/stuck-at are split for the same
    reason: a blanked channel and a frozen channel look nothing alike.
    """

    BIAS = "bias"
    RAMP = "ramp"
    SCALING = "scaling"
    DRIFT = "drift"
    NOISE = "noise"
    REPLAY = "replay"
    SPOOF = "spoof"
    MASK = "mask"
    DROPOUT = "dropout"
    STUCK_AT = "stuck_at"
    COORDINATED = "coordinated"


class Verdict(str, Enum):
    """M4's output classes, as far as this simulator can supply them.

    `GENUINE` is deliberately never produced here - genuine degradation cannot
    be simulated, it has to be measured, which is what Tier C (SDU, RWTH, SNL,
    UL Purdue) is for. A corpus built only from this module trains a detector
    that has never seen a real degrading cell, and will flag every one of them.
    """

    CLEAN = "clean"
    INJECTED = "injected"            # deliberate falsification
    SENSOR_FAULT = "sensor_fault"    # looks like failing hardware
    GENUINE = "genuine"              # real degradation - Tier C, not from here


#: Which verdict each family is labelled with. Drift, dropout and stuck-at are
#: sensor faults rather than injections because that is what they look like on
#: the wire - and an attacker who wants to hide will choose exactly these.
VERDICT_OF: dict[AttackFamily, Verdict] = {
    AttackFamily.BIAS: Verdict.INJECTED,
    AttackFamily.RAMP: Verdict.INJECTED,
    AttackFamily.SCALING: Verdict.INJECTED,
    AttackFamily.DRIFT: Verdict.SENSOR_FAULT,
    AttackFamily.NOISE: Verdict.SENSOR_FAULT,
    AttackFamily.REPLAY: Verdict.INJECTED,
    AttackFamily.SPOOF: Verdict.INJECTED,
    AttackFamily.MASK: Verdict.INJECTED,
    AttackFamily.DROPOUT: Verdict.SENSOR_FAULT,
    AttackFamily.STUCK_AT: Verdict.SENSOR_FAULT,
    AttackFamily.COORDINATED: Verdict.INJECTED,
}


# --------------------------------------------------------------------------
# Specs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AttackSpec:
    """One attack, fully parameterised and reproducible."""

    family: AttackFamily
    channels: tuple[str, ...] = ("voltage_V",)
    magnitude: float = 1.0
    #: +1 raises the channel, -1 lowers it, 0 lets the rng choose per window.
    sign: int = 0
    #: Clip the result back inside the cell's own observed envelope. An
    #: attacker who leaves it is detectable by a range check alone, which
    #: would flatter our detection numbers. Leave this on unless the point of
    #: the run is to measure how much the range check catches for free.
    respect_limits: bool = True
    #: REPLAY only: minimum distance, in samples, between the replayed window
    #: and the window it overwrites.
    replay_gap: int = 0

    def __post_init__(self) -> None:
        bad = [c for c in self.channels if c not in ATTACKABLE_CHANNELS]
        if bad:
            raise ValueError(
                f"{bad} not attackable. The adversary sits on the sensor bus "
                f"and can only touch {list(ATTACKABLE_CHANNELS)}; capacity and "
                "cycle index are derived downstream, not transmitted."
            )
        if not self.channels:
            raise ValueError("an attack must name at least one channel")

    @property
    def name(self) -> str:
        return f"{self.family.value}[{'+'.join(c[0] for c in self.channels)}]"

    @property
    def verdict(self) -> Verdict:
        return VERDICT_OF[self.family]


@dataclass(frozen=True)
class Window:
    """A half-open [start, stop) row range within one cell's frame."""

    start: int
    stop: int

    def __len__(self) -> int:
        return self.stop - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass
class Injection:
    """A clean window, its corrupted twin, and everything needed to score them."""

    clean: pd.DataFrame
    corrupted: pd.DataFrame
    mask: np.ndarray          # per-sample: was this row altered
    spec: AttackSpec
    record: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Channel statistics
# --------------------------------------------------------------------------


def robust_scale(s: pd.Series) -> float:
    """The channel's natural spread, as a standard-deviation equivalent.

    IQR/1.349 rather than std, because a drive cycle's std is dominated by the
    load profile's own excursions and a single test artefact can double it. The
    fallbacks matter more than they look: a channel that never moves (CALCE's
    all-zero placeholder columns) would otherwise give a scale of 0 and turn
    every magnitude into a no-op that silently reports as an attack.
    """
    v = s.dropna().to_numpy(dtype="float64")
    if v.size < 2:
        return 1.0
    q1, q3 = np.percentile(v, [25, 75])
    iqr = (q3 - q1) / 1.349
    if iqr > 1e-12:
        return float(iqr)
    sd = float(np.std(v))
    if sd > 1e-12:
        return sd
    med = float(np.abs(np.median(v)))
    return med if med > 1e-12 else 1.0


def available_channels(df: pd.DataFrame,
                       channels: Sequence[str] = ATTACKABLE_CHANNELS,
                       min_coverage: float = 0.5) -> tuple[str, ...]:
    """Channels this cell actually recorded.

    CALCE has no temperature column at all and its internal-resistance columns
    are all-zero placeholders; attacking either produces a labelled "attack"
    that changed nothing. Coverage is checked against the data rather than the
    capability flag because the flag is per dataset and this is per cell - UL
    Purdue declares temperature and one of its 22 cells does not have it.
    """
    out = []
    for c in channels:
        if c not in df.columns:
            continue
        col = df[c]
        if col.notna().mean() < min_coverage:
            continue
        if col.dropna().nunique() < 2:   # constant column = placeholder
            continue
        out.append(c)
    return tuple(out)


class CellStats:
    """Per-channel scale and envelope, computed once over the whole cell.

    Computing these per window would make `magnitude` mean something different
    in every window, which is exactly what a magnitude sweep must not do.

    Only channels that pass `available_channels` get an entry, and `inject`
    keys off that: it is the single place where "this cell has no temperature"
    turns into "this attack was not applied" rather than into a labelled window
    that nothing actually happened to.
    """

    def __init__(self, df: pd.DataFrame):
        self.scale: dict[str, float] = {}
        self.lo: dict[str, float] = {}
        self.hi: dict[str, float] = {}
        for c in available_channels(df):
            col = df[c]
            self.scale[c] = robust_scale(col)
            v = col.dropna()
            self.lo[c], self.hi[c] = float(v.min()), float(v.max())


# --------------------------------------------------------------------------
# Window sampling
# --------------------------------------------------------------------------


def sample_windows(n_rows: int, length: int, count: int,
                   rng: np.random.Generator,
                   stride: int | None = None) -> list[Window]:
    """Non-overlapping windows at random positions.

    Non-overlapping because overlapping windows leak: the same samples end up
    in train and test, and the detector scores far better than it will in the
    field. `stride` quantises the start positions, which keeps windows aligned
    to a coarse grid so two runs with different seeds still cover the cell
    comparably.
    """
    if length <= 0 or n_rows < length or count <= 0:
        return []
    stride = stride or length
    n_slots = (n_rows - length) // stride + 1
    if n_slots <= 0:
        return []
    take = min(count, n_slots)
    slots = rng.choice(n_slots, size=take, replace=False)
    return [Window(int(s) * stride, int(s) * stride + length) for s in sorted(slots)]


# --------------------------------------------------------------------------
# The attack primitives
#
# Each takes the full cell frame (some need context outside the window), the
# window, the resolved channel list, and returns the modified window frame.
# --------------------------------------------------------------------------


def _shape_bias(n: int) -> np.ndarray:
    return np.ones(n)


def _shape_ramp(n: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def _shape_drift(n: int) -> np.ndarray:
    """sqrt-shaped, because that is the shape SEI-driven degradation has.

    A linear ramp and a sqrt ramp end at the same place; only the curvature
    differs. That is the whole point of the sensor-drift attack - it is built
    to land inside the envelope of things that happen to real cells, so the
    detector cannot fall back on "no real process looks like this".
    """
    return np.sqrt(np.linspace(0.0, 1.0, n))


_SHAPES = {
    AttackFamily.BIAS: _shape_bias,
    AttackFamily.RAMP: _shape_ramp,
    AttackFamily.DRIFT: _shape_drift,
}


def _apply_additive(win: pd.DataFrame, spec: AttackSpec, channels: Sequence[str],
                    stats: CellStats, sign: int) -> np.ndarray:
    n = len(win)
    shape = _SHAPES[spec.family](n) * sign * spec.magnitude
    touched = np.ones(n, dtype=bool)
    for c in channels:
        win[c] = win[c].to_numpy(dtype="float64") + shape * stats.scale[c]
    return touched


def _apply_scaling(win: pd.DataFrame, spec: AttackSpec, channels: Sequence[str],
                   sign: int) -> np.ndarray:
    gain = 1.0 + sign * spec.magnitude
    for c in channels:
        win[c] = win[c].to_numpy(dtype="float64") * gain
    return np.ones(len(win), dtype=bool)


def _apply_noise(win: pd.DataFrame, spec: AttackSpec, channels: Sequence[str],
                 stats: CellStats, rng: np.random.Generator) -> np.ndarray:
    """Add zero-mean Gaussian noise - a sensor losing precision.

    The odd one out among the additive families, and deliberately so. Every
    other one shifts the signal somewhere it should not be; this one leaves the
    mean exactly where it was and only widens the spread. So the checks that
    catch a bias - "is this reading plausible", "does it agree with the other
    channels on average" - all pass, and what breaks instead is sample-to-sample
    smoothness, which is a different detector entirely.

    Being zero-mean also means the delivered `delta_*` is roughly 3x the
    magnitude rather than equal to it: the manifest records the largest excursion,
    and the largest of ~500 draws lands about three standard deviations out.
    """
    n = len(win)
    for c in channels:
        sd = spec.magnitude * stats.scale[c]
        win[c] = win[c].to_numpy(dtype="float64") + rng.normal(0.0, sd, n)
    return np.ones(n, dtype=bool)


def _apply_replay(df: pd.DataFrame, win_out: pd.DataFrame, window: Window,
                  spec: AttackSpec, channels: Sequence[str],
                  rng: np.random.Generator) -> np.ndarray:
    """Paste an earlier healthy stretch of the same cell over this window.

    The replayed data is real, self-consistent telemetry, so every single
    channel check passes on it. What breaks is the relationship to *time* -
    charge throughput no longer matches the capacity trajectory, and the state
    of health implied by the replayed window disagrees with its neighbours.
    That is the only handle M4 has here, which is why replay is a separate
    class rather than another flavour of injection.
    """
    n = len(window)
    gap = max(spec.replay_gap, n)
    starts = [s for s in range(0, len(df) - n) if abs(s - window.start) >= gap]
    if not starts:
        return np.zeros(n, dtype=bool)
    src_start = int(rng.choice(starts))
    donor = df.iloc[src_start:src_start + n]
    for c in channels:
        win_out[c] = donor[c].to_numpy(dtype="float64")
    return np.ones(n, dtype=bool)


def _apply_spoof(win: pd.DataFrame, spec: AttackSpec, channels: Sequence[str],
                 stats: CellStats, rng: np.random.Generator) -> np.ndarray:
    """Fabricate a fault that is not happening.

    The signature is the one a developing internal short would produce: voltage
    sags while temperature rises. It is fabricated coherently across those two
    channels precisely so that a naive per-channel detector believes it - the
    tell is that current does not move, and a real internal short draws one.
    """
    n = len(win)
    centre = rng.integers(n // 4, max(n // 4 + 1, 3 * n // 4))
    sigma = max(n / 8.0, 2.0)
    bump = np.exp(-0.5 * ((np.arange(n) - centre) / sigma) ** 2)
    #: a fault pulls voltage down and temperature up; current is left alone
    direction = {"voltage_V": -1.0, "temperature_C": +1.0, "current_A": -1.0}
    for c in channels:
        delta = bump * direction[c] * spec.magnitude * stats.scale[c]
        win[c] = win[c].to_numpy(dtype="float64") + delta
    return bump > 0.05


def _apply_mask(win: pd.DataFrame, spec: AttackSpec,
                channels: Sequence[str]) -> np.ndarray:
    """Hide a genuine fault by smoothing the evidence away.

    The safety-critical one. Every other family adds something that was not
    there; this removes something that was, by pulling each sample toward a
    rolling baseline. At magnitude 1 the window is its own baseline - perfectly
    healthy-looking, and perfectly wrong. Nothing in the data is out of range,
    so range checks and per-sample plausibility both pass.
    """
    frac = float(np.clip(spec.magnitude, 0.0, 1.0))
    k = max(5, len(win) // 16)
    for c in channels:
        v = win[c].astype("float64")
        base = v.rolling(k, center=True, min_periods=1).median()
        win[c] = base + (v - base) * (1.0 - frac)
    return np.ones(len(win), dtype=bool)


def _segment(n: int, frac: float, rng: np.random.Generator) -> tuple[int, int]:
    length = int(np.clip(round(frac * n), 1, n))
    start = int(rng.integers(0, n - length + 1))
    return start, start + length


def _apply_dropout(win: pd.DataFrame, spec: AttackSpec, channels: Sequence[str],
                   rng: np.random.Generator) -> np.ndarray:
    a, b = _segment(len(win), spec.magnitude, rng)
    for c in channels:
        win.iloc[a:b, win.columns.get_loc(c)] = np.nan
    mask = np.zeros(len(win), dtype=bool)
    mask[a:b] = True
    return mask


def _apply_stuck(win: pd.DataFrame, spec: AttackSpec, channels: Sequence[str],
                 rng: np.random.Generator) -> np.ndarray:
    a, b = _segment(len(win), spec.magnitude, rng)
    for c in channels:
        col = win[c].to_numpy(dtype="float64").copy()
        col[a:b] = col[a]
        win[c] = col
    mask = np.zeros(len(win), dtype=bool)
    mask[a:b] = True
    return mask


def _apply_coordinated(win: pd.DataFrame, spec: AttackSpec,
                       channels: Sequence[str], sign: int) -> np.ndarray:
    """The constraint-aware adversary: scale V and I together, and heat with I^2.

    This is the one that matters. Scaling voltage and current by the same gain
    leaves V/I - the apparent ohmic resistance - untouched, so an Ohm's-law
    check sees nothing. Joule heating goes as I^2 R, so the temperature *rise*
    above the window's own baseline is scaled by g^2 and the thermal residual
    stays small too.

    What it cannot preserve is coulomb counting. Charge throughput is the
    integral of the scaled current, so it moves by g while the capacity
    trajectory and the OCV-SOC curve - neither of which the attacker can reach -
    do not. That single surviving inconsistency is the entire case for M1 being
    a useful trust anchor, and measuring how small a `g` M4 can still catch
    through it is the headline number this simulator exists to produce.
    """
    g = 1.0 + sign * spec.magnitude
    for c in channels:
        v = win[c].to_numpy(dtype="float64")
        if c == "temperature_C":
            base = np.nanmin(v) if np.isfinite(v).any() else 0.0
            win[c] = base + (v - base) * (g * g)
        else:
            win[c] = v * g
    return np.ones(len(win), dtype=bool)


# --------------------------------------------------------------------------
# The public entry point
# --------------------------------------------------------------------------


def inject(df: pd.DataFrame, window: Window, spec: AttackSpec,
           rng: np.random.Generator, stats: CellStats | None = None) -> Injection:
    """Corrupt one window of one cell, and return it beside its clean twin.

    Raises `PermissionError` on Tier T data - see `assert_attackable`. That
    check is here rather than in the corpus builder because this is the
    function that does the damage, and a guard you can bypass by calling the
    inner function is not a guard.
    """
    assert_attackable(df)
    stats = stats or CellStats(df)

    channels = tuple(c for c in spec.channels if c in stats.scale)
    clean = df.iloc[window.slice].reset_index(drop=True)
    corrupted = clean.copy()

    if not channels:
        # Nothing to attack - CALCE has no temperature, so a thermal attack on
        # it is a no-op. Returned as a zero-effect record rather than raised,
        # so a sweep over (dataset x attack) does not need a special case per
        # missing channel; `applied` in the record says what happened.
        rec = _record(df, window, spec, channels, clean, corrupted,
                      np.zeros(len(clean), dtype=bool), 0, applied=False)
        return Injection(clean, corrupted, np.zeros(len(clean), dtype=bool), spec, rec)

    sign = spec.sign if spec.sign in (1, -1) else int(rng.choice([-1, 1]))

    if spec.family in _SHAPES:
        mask = _apply_additive(corrupted, spec, channels, stats, sign)
    elif spec.family is AttackFamily.SCALING:
        mask = _apply_scaling(corrupted, spec, channels, sign)
    elif spec.family is AttackFamily.NOISE:
        mask = _apply_noise(corrupted, spec, channels, stats, rng)
    elif spec.family is AttackFamily.REPLAY:
        mask = _apply_replay(df, corrupted, window, spec, channels, rng)
    elif spec.family is AttackFamily.SPOOF:
        mask = _apply_spoof(corrupted, spec, channels, stats, rng)
    elif spec.family is AttackFamily.MASK:
        mask = _apply_mask(corrupted, spec, channels)
    elif spec.family is AttackFamily.DROPOUT:
        mask = _apply_dropout(corrupted, spec, channels, rng)
    elif spec.family is AttackFamily.STUCK_AT:
        mask = _apply_stuck(corrupted, spec, channels, rng)
    elif spec.family is AttackFamily.COORDINATED:
        mask = _apply_coordinated(corrupted, spec, channels, sign)
    else:  # pragma: no cover - AttackFamily is exhaustive above
        raise ValueError(f"unhandled family {spec.family}")

    clipped = 0.0
    if spec.respect_limits and spec.family is not AttackFamily.DROPOUT:
        for c in channels:
            if c not in stats.lo:
                continue
            pre = corrupted[c].to_numpy(dtype="float64")
            post = np.clip(pre, stats.lo[c], stats.hi[c])
            clipped = max(clipped, float(np.mean(~np.isclose(pre, post))))
            corrupted[c] = post

    rec = _record(df, window, spec, channels, clean, corrupted, mask, sign)
    rec["clipped_frac"] = clipped
    return Injection(clean, corrupted, mask, spec, rec)


def _record(df: pd.DataFrame, window: Window, spec: AttackSpec,
            channels: Sequence[str], clean: pd.DataFrame,
            corrupted: pd.DataFrame, mask: np.ndarray, sign: int,
            applied: bool = True) -> dict:
    """Window-level manifest row.

    `delta_*` is the honest half of the magnitude story: the largest absolute
    change actually made, in the channel's own units. `respect_limits` clipping
    and a saturated channel both mean the requested magnitude and the delivered
    one differ, and only the delivered one belongs in a results table.
    """
    rec = {
        "dataset_id": df.attrs.get("dataset_id"),
        "cell_id": df.attrs.get("cell_id"),
        "trust_tier": getattr(df.attrs.get("trust_tier"), "value", None),
        "family": spec.family.value,
        "verdict": spec.verdict.value,
        "channels": ",".join(channels),
        "magnitude": float(spec.magnitude),
        "sign": int(sign),
        "respect_limits": bool(spec.respect_limits),
        "start": window.start,
        "n_samples": len(window),
        "n_altered": int(mask.sum()),
        "applied": bool(applied),
        # `respect_limits` keeps the attack inside the cell's envelope, but a
        # large injection near the envelope edge saturates against it, and a
        # flat-topped channel is an artefact of *our* clipping rather than of
        # the attack. Recording the fraction makes that visible instead of
        # letting it inflate the detection rate at high magnitude.
        "clipped_frac": 0.0,
    }
    for c in ATTACKABLE_CHANNELS:
        if c in clean.columns and c in channels:
            d = (corrupted[c].to_numpy(dtype="float64")
                 - clean[c].to_numpy(dtype="float64"))
            finite = d[np.isfinite(d)]
            rec[f"delta_{c}"] = float(np.abs(finite).max()) if finite.size else 0.0
        else:
            rec[f"delta_{c}"] = 0.0
    return rec


# --------------------------------------------------------------------------
# Corpus construction
# --------------------------------------------------------------------------


def tier_f_cells(src: DataSource,
                 dataset_ids: Sequence[str] = TIER_F_DATASETS) -> list[CellRef]:
    """Every attackable cell, with the tier resolved per cell rather than per set.

    XJTU is the reason this exists: the spec says Tier V and only Batch-5's
    random-walk cells are re-tiered to F by the loader. Filtering on the
    dataset id would drag 47 Tier V cells into the attack corpus.
    """
    cells: list[CellRef] = []
    for ds in dataset_ids:
        for cell in list_cells(src, ds):
            if cell.meta.get("trust_tier") is TrustTier.FIELD:
                cells.append(cell)
    return cells


def default_plan(magnitudes: Sequence[float] | None = None) -> list[AttackSpec]:
    """One spec per (family x channel-set), before the magnitude sweep.

    Channel choices are not arbitrary. Voltage is the FDI target because SOH
    reads off it; current carries the coulomb count; temperature is the one
    channel with thermal mass behind it, which is what makes an injected
    temperature hard to keep self-consistent. Coordinated gets all three,
    because a single-channel coordinated attack is just a scaling attack.
    """
    v, i, t = "voltage_V", "current_A", "temperature_C"
    base: list[tuple[AttackFamily, tuple[str, ...]]] = [
        (AttackFamily.BIAS, (v,)),
        (AttackFamily.BIAS, (t,)),
        (AttackFamily.RAMP, (v,)),
        (AttackFamily.SCALING, (i,)),
        (AttackFamily.DRIFT, (v,)),
        (AttackFamily.DRIFT, (t,)),
        (AttackFamily.NOISE, (v,)),
        (AttackFamily.REPLAY, (v, i, t)),
        (AttackFamily.SPOOF, (v, t)),
        (AttackFamily.MASK, (v,)),
        (AttackFamily.DROPOUT, (v,)),
        (AttackFamily.STUCK_AT, (t,)),
        (AttackFamily.COORDINATED, (v, i, t)),
    ]
    mags = list(magnitudes) if magnitudes is not None else [0.25, 0.5, 1.0, 2.0, 4.0]

    #: gain errors. A spread multiple of 4 is a plausible bias; a gain of 4 is a
    #: factor-of-five reading no BMS would accept, so these sweep the same
    #: relative range compressed twentyfold - 4.0 becomes a 20 % gain error.
    gain = {AttackFamily.SCALING, AttackFamily.COORDINATED}
    #: fractions of the window. These are not magnitudes in the channel at all,
    #: so they are rescaled to span (0, 1] instead: the largest requested value
    #: blanks, freezes or flattens the whole window.
    fraction = {AttackFamily.MASK, AttackFamily.DROPOUT, AttackFamily.STUCK_AT}
    top = max(mags) if mags else 1.0

    specs = []
    for family, channels in base:
        if family is AttackFamily.REPLAY:
            # replay has no magnitude axis - the data it pastes in is unmodified
            specs.append(AttackSpec(family, channels, magnitude=float("nan")))
            continue
        for m in mags:
            if family in gain:
                mag = m / 20.0
            elif family in fraction:
                mag = m / top
            else:
                mag = m
            specs.append(AttackSpec(family, channels, magnitude=round(mag, 4)))
    return specs


def iter_injections(src: DataSource, cells: Sequence[CellRef],
                    specs: Sequence[AttackSpec], windows_per_cell: int = 8,
                    window_length: int = 512, seed: int = 0,
                    max_rows: int | None = None) -> Iterator[Injection]:
    """Walk cells, cut windows, and apply every spec to every window.

    One cell is held in memory at a time - Farasis-scale frames do not fit
    otherwise, and NASA #11's `steps.parquet` is 8.6 M rows on its own.
    `max_rows` truncates a cell before windowing, which is what makes a
    smoke-test pass over the whole of Tier F finish in a minute.
    """
    rng = np.random.default_rng(seed)
    for cell in cells:
        df = load_cell(src, cell)
        if max_rows is not None and len(df) > max_rows:
            attrs = dict(df.attrs)
            df = df.iloc[:max_rows].reset_index(drop=True)
            df.attrs.update(attrs)
        have = available_channels(df)
        if not have:
            continue
        stats = CellStats(df)
        windows = sample_windows(len(df), window_length, windows_per_cell, rng)
        for w in windows:
            for spec in specs:
                if not any(c in have for c in spec.channels):
                    continue
                usable = tuple(c for c in spec.channels if c in have)
                yield inject(df, w, replace(spec, channels=usable), rng, stats)


def build_corpus(src: DataSource, cells: Sequence[CellRef],
                 specs: Sequence[AttackSpec], windows_per_cell: int = 8,
                 window_length: int = 512, seed: int = 0,
                 max_rows: int | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Materialise the labelled corpus: (samples, manifest).

    `samples` is long-format - one row per sample per window, with the clean
    twin and the corrupted window sharing a `pair_id`. `manifest` is one row
    per window with the labels and the delivered magnitudes. Keeping the
    strings out of the sample table is what keeps a 100 k-window corpus in the
    hundreds of megabytes rather than the tens of gigabytes.

    For anything bigger than a smoke test, stream `iter_injections` to Parquet
    shards instead of collecting it all here.
    """
    frames: list[pd.DataFrame] = []
    manifest: list[dict] = []
    emitted_clean: set[tuple] = set()
    keep = list(CANONICAL_COLUMNS)

    for n, inj in enumerate(iter_injections(src, cells, specs, windows_per_cell,
                                            window_length, seed, max_rows)):
        rec = inj.record
        pair_id = f"{rec['dataset_id']}|{rec['cell_id']}|{rec['start']}"
        clean_id = f"{pair_id}|clean"

        if clean_id not in emitted_clean:
            emitted_clean.add(clean_id)
            c = inj.clean[keep].copy()
            c.insert(0, "window_id", clean_id)
            c.insert(1, "sample_idx", np.arange(len(c)))
            c["altered"] = False
            frames.append(c)
            manifest.append({
                **{k: rec[k] for k in ("dataset_id", "cell_id", "trust_tier",
                                       "start", "n_samples")},
                "window_id": clean_id, "pair_id": pair_id,
                "family": "none", "verdict": Verdict.CLEAN.value,
                "channels": "", "magnitude": 0.0, "sign": 0,
                "respect_limits": True, "n_altered": 0, "applied": True,
                "clipped_frac": 0.0,
                **{f"delta_{c}": 0.0 for c in ATTACKABLE_CHANNELS},
            })

        window_id = f"{pair_id}|{rec['family']}|{rec['channels']}|{rec['magnitude']}|{n}"
        x = inj.corrupted[keep].copy()
        x.insert(0, "window_id", window_id)
        x.insert(1, "sample_idx", np.arange(len(x)))
        x["altered"] = inj.mask
        frames.append(x)
        manifest.append({**rec, "window_id": window_id, "pair_id": pair_id})

    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    samples = pd.concat(frames, ignore_index=True)
    for c in keep:
        samples[c] = samples[c].astype("float32")
    # `attrs` carries the Capabilities dataclass, which pandas writes into the
    # Parquet metadata and pyarrow cannot serialise. Everything in it is already
    # in the manifest, so drop it rather than teaching the writer about it.
    samples.attrs.clear()
    return samples, pd.DataFrame(manifest)


__all__ = [
    "ATTACKABLE_CHANNELS", "TIER_F_DATASETS", "AttackFamily", "AttackSpec",
    "CellStats", "Injection", "Verdict", "VERDICT_OF", "Window",
    "available_channels", "build_corpus", "default_plan", "inject",
    "iter_injections", "robust_scale", "sample_windows", "tier_f_cells",
]
