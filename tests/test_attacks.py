"""Attack simulator tests.

Two things have to hold, and they pull in opposite directions.

The attacks must actually change the data - an injection that quietly does
nothing still gets a "corrupted" label, and a detector trained on that corpus
learns to call clean data corrupted. So most of these tests assert that a
specific, measurable thing moved.

And the attacks must stay plausible. An injection that leaves the cell's
observed voltage envelope, or that a range check catches for free, inflates
every detection number we report. So the rest assert that the physics the
attacker is meant to respect is still respected.

The Tier T guard is tested from both directions, as it is in test_loader.py -
that rule is the reason the M4 result is not circular.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_loader import (  # noqa: E402
    CANONICAL_COLUMNS, DataSource, TrustTier, list_cells, load_cell,
)
from battery_loader.attacks import (  # noqa: E402
    ATTACKABLE_CHANNELS, AttackFamily, AttackSpec, CellStats, Verdict, Window,
    available_channels, build_corpus, default_plan, inject, robust_scale,
    sample_windows, tier_f_cells,
)

N = 2000


def synthetic(tier: TrustTier = TrustTier.FIELD, n: int = N) -> pd.DataFrame:
    """A drive-cycle-ish cell: random-walk current, V that follows it, T lagging.

    Deliberately built so the physics the attacks target actually holds - V and
    I are coupled through a fixed resistance and T rises with I^2 - because a
    test frame where they are independent would let a broken coordinated attack
    pass.
    """
    rng = np.random.default_rng(7)
    t = np.arange(n, dtype="float64")
    # mean-reverting rather than a pure random walk: an unbounded walk drifts
    # into the clip and sits there, which makes whole windows constant and
    # quietly turns most of these tests into no-ops.
    i = np.zeros(n)
    for k in range(1, n):
        i[k] = 0.995 * i[k - 1] + rng.normal(0, 0.25)
    ocv = 3.9 - 0.0002 * t
    v = ocv + 0.05 * i
    temp = 25.0 + np.convolve(i ** 2, np.ones(50) / 50, mode="same") * 0.4
    df = pd.DataFrame({
        "time_s": t,
        "voltage_V": v,
        "current_A": i,
        "temperature_C": temp,
        "capacity_Ah": np.cumsum(i) / 3600.0,
        "cycle_index": (t // 500).astype("float64"),
    })[CANONICAL_COLUMNS]
    df.attrs.update(dataset_id="SYNTH", cell_id="c0", trust_tier=tier)
    return df


@pytest.fixture
def clean() -> pd.DataFrame:
    return synthetic()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


WINDOW = Window(500, 1012)


# --------------------------------------------------------------------------
# The quarantine
# --------------------------------------------------------------------------


def test_tier_t_cannot_be_injected(rng):
    """The guard lives in `inject`, not in the corpus builder.

    A check that only the outer loop performs is a check anyone who calls the
    inner function bypasses without noticing.
    """
    cal = synthetic(TrustTier.CALIBRATION)
    with pytest.raises(PermissionError, match="circular"):
        inject(cal, WINDOW, AttackSpec(AttackFamily.BIAS), rng)


def test_tier_f_can_be_injected(clean, rng):
    inj = inject(clean, WINDOW, AttackSpec(AttackFamily.BIAS, magnitude=1.0), rng)
    assert inj.record["applied"]
    assert inj.record["delta_voltage_V"] > 0


def test_capacity_and_cycle_index_are_not_attackable():
    """The adversary is on the sensor bus, and capacity is derived downstream.

    Letting an attack write capacity directly would model an adversary with a
    capability nobody has, and would make M1's coulomb-counting constraint -
    the one thing the coordinated attack cannot defeat - look defeatable.
    """
    for col in ("capacity_Ah", "cycle_index", "time_s"):
        with pytest.raises(ValueError, match="not attackable"):
            AttackSpec(AttackFamily.BIAS, (col,))


# --------------------------------------------------------------------------
# Pairing
# --------------------------------------------------------------------------


def test_clean_twin_is_untouched(clean, rng):
    """Every attack is reported against the exact window it corrupted."""
    before = clean.copy()
    inj = inject(clean, WINDOW, AttackSpec(AttackFamily.BIAS, magnitude=2.0), rng)
    pd.testing.assert_frame_equal(clean, before)          # source unmodified
    pd.testing.assert_frame_equal(
        inj.clean, before.iloc[WINDOW.slice].reset_index(drop=True))


def test_windows_do_not_overlap(rng):
    """Overlapping windows leak the same samples into train and test."""
    ws = sample_windows(10_000, 512, 12, rng)
    assert len(ws) == 12
    spans = sorted((w.start, w.stop) for w in ws)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_sampling_degrades_gracefully(rng):
    assert sample_windows(100, 512, 4, rng) == []
    assert len(sample_windows(1024, 512, 99, rng)) == 2   # only 2 slots exist


# --------------------------------------------------------------------------
# Each family does what it claims
# --------------------------------------------------------------------------


@pytest.mark.parametrize("family,channels,magnitude", [
    (AttackFamily.BIAS, ("voltage_V",), 2.0),
    (AttackFamily.RAMP, ("voltage_V",), 2.0),
    (AttackFamily.DRIFT, ("temperature_C",), 2.0),
    (AttackFamily.SCALING, ("current_A",), 0.2),
    (AttackFamily.NOISE, ("current_A",), 1.0),
    (AttackFamily.REPLAY, ATTACKABLE_CHANNELS, float("nan")),
    (AttackFamily.SPOOF, ("voltage_V", "temperature_C"), 3.0),
    (AttackFamily.MASK, ("voltage_V",), 1.0),
    (AttackFamily.DROPOUT, ("voltage_V",), 0.5),
    (AttackFamily.STUCK_AT, ("temperature_C",), 0.5),
    (AttackFamily.COORDINATED, ATTACKABLE_CHANNELS, 0.2),
])
def test_every_family_changes_the_data(clean, rng, family, channels, magnitude):
    """A labelled attack that changed nothing is a mislabelled clean window."""
    spec = AttackSpec(family, tuple(channels), magnitude=magnitude)
    inj = inject(clean, WINDOW, spec, rng)
    a = inj.clean[list(channels)].to_numpy(dtype="float64")
    b = inj.corrupted[list(channels)].to_numpy(dtype="float64")
    differs = ~np.isclose(a, b, equal_nan=True)
    assert differs.any(), f"{family.value} left the window identical"
    assert inj.mask.sum() > 0


def test_bias_magnitude_is_measured_in_robust_spreads(clean, rng):
    scale = robust_scale(clean["voltage_V"])
    spec = AttackSpec(AttackFamily.BIAS, ("voltage_V",), magnitude=1.0,
                      sign=1, respect_limits=False)
    inj = inject(clean, WINDOW, spec, rng)
    delta = inj.corrupted["voltage_V"] - inj.clean["voltage_V"]
    assert np.allclose(delta, scale)


@pytest.mark.parametrize("family", [AttackFamily.BIAS, AttackFamily.RAMP,
                                    AttackFamily.DRIFT])
def test_delivered_magnitude_grows_with_requested(clean, rng, family):
    """The sweep axis has to be monotone or the detection curve is meaningless."""
    deltas = []
    for m in (0.5, 1.0, 2.0, 4.0):
        spec = AttackSpec(family, ("voltage_V",), magnitude=m, sign=1,
                          respect_limits=False)
        deltas.append(inject(clean, WINDOW, spec, rng).record["delta_voltage_V"])
    assert deltas == sorted(deltas)
    assert deltas[0] < deltas[-1]


def test_drift_is_monotone_and_curved(clean, rng):
    """Drift mimics degradation: monotone, and sqrt-shaped rather than linear.

    A linear ramp of the same endpoint is a different attack; if drift were
    linear, the two families would be one and the sensor-drift case - the
    hardest one to separate from real ageing - would not be represented.
    """
    spec = AttackSpec(AttackFamily.DRIFT, ("voltage_V",), magnitude=4.0,
                      sign=1, respect_limits=False)
    inj = inject(clean, WINDOW, spec, rng)
    d = (inj.corrupted["voltage_V"] - inj.clean["voltage_V"]).to_numpy()
    assert np.all(np.diff(d) >= -1e-12), "drift must not reverse"
    # sqrt reaches its half-way point at a quarter of the window; a line does
    # not, and that curvature is the only thing separating the two families.
    assert d[len(d) // 4] > 0.45 * d[-1]


def test_noise_widens_the_spread_without_moving_the_mean(clean, rng):
    """A noisy sensor is not a biased one.

    This is what separates `noise` from every other additive family: the mean
    stays put, so the plausibility and cross-channel-average checks that catch a
    bias all pass here. Only sample-to-sample smoothness gives it away.
    """
    spec = AttackSpec(AttackFamily.NOISE, ("voltage_V",), magnitude=0.5,
                      respect_limits=False)
    inj = inject(clean, WINDOW, spec, rng)
    a, b = inj.clean["voltage_V"], inj.corrupted["voltage_V"]
    scale = robust_scale(clean["voltage_V"])

    assert abs(b.mean() - a.mean()) < 0.2 * scale, "noise moved the mean"

    # Variances add, so the window's spread grows by far less than the noise
    # itself: at 0.5 spreads on top of a load profile that already dominates,
    # std moves about 6 %. Worth pinning, because it means `v_std` is a poor
    # detector for this family and roughness is the one that works.
    expected = np.hypot(a.std(), 0.5 * scale)
    assert np.isclose(b.std(), expected, rtol=0.2)

    rough_before = np.abs(np.diff(a)).mean()
    rough_after = np.abs(np.diff(b)).mean()
    assert rough_after > 2 * rough_before, "noise left the signal as smooth"


def test_noise_magnitude_is_a_standard_deviation_in_spreads(clean, rng):
    spec = AttackSpec(AttackFamily.NOISE, ("voltage_V",), magnitude=0.5,
                      respect_limits=False)
    inj = inject(clean, WINDOW, spec, rng)
    delta = (inj.corrupted["voltage_V"] - inj.clean["voltage_V"]).to_numpy()
    expected = 0.5 * robust_scale(clean["voltage_V"])
    assert np.isclose(delta.std(), expected, rtol=0.15)


def test_mask_suppresses_real_variation(clean, rng):
    """The masked-fault case: nothing added, evidence removed."""
    spec = AttackSpec(AttackFamily.MASK, ("voltage_V",), magnitude=1.0)
    inj = inject(clean, WINDOW, spec, rng)
    rough_before = np.abs(np.diff(inj.clean["voltage_V"])).mean()
    rough_after = np.abs(np.diff(inj.corrupted["voltage_V"])).mean()
    assert rough_after < 0.5 * rough_before
    # and it stays inside the envelope, so a range check sees nothing
    v = inj.corrupted["voltage_V"]
    assert v.min() >= inj.clean["voltage_V"].min() - 1e-9
    assert v.max() <= inj.clean["voltage_V"].max() + 1e-9


def test_dropout_blanks_a_contiguous_segment(clean, rng):
    spec = AttackSpec(AttackFamily.DROPOUT, ("voltage_V",), magnitude=0.25)
    inj = inject(clean, WINDOW, spec, rng)
    missing = inj.corrupted["voltage_V"].isna().to_numpy()
    assert missing.sum() == pytest.approx(0.25 * len(inj.corrupted), abs=2)
    assert np.array_equal(missing, inj.mask)
    idx = np.flatnonzero(missing)
    assert idx[-1] - idx[0] + 1 == len(idx), "dropout must be one contiguous gap"


def test_stuck_at_freezes_the_channel(clean, rng):
    spec = AttackSpec(AttackFamily.STUCK_AT, ("temperature_C",), magnitude=0.5)
    inj = inject(clean, WINDOW, spec, rng)
    frozen = inj.corrupted["temperature_C"].to_numpy()[inj.mask]
    assert np.allclose(frozen, frozen[0])


def test_replay_pastes_real_telemetry_from_the_same_cell(clean, rng):
    """Replayed data passes every single-channel check, because it is real."""
    spec = AttackSpec(AttackFamily.REPLAY, ("voltage_V",), replay_gap=512)
    inj = inject(clean, WINDOW, spec, rng)
    replayed = inj.corrupted["voltage_V"].to_numpy()
    source = clean["voltage_V"].to_numpy()
    hits = [s for s in range(len(source) - len(replayed) + 1)
            if np.allclose(source[s:s + len(replayed)], replayed)]
    assert hits, "replayed window is not a real stretch of this cell"
    assert all(abs(s - WINDOW.start) >= 512 for s in hits)


# --------------------------------------------------------------------------
# The coordinated adversary - the case the whole architecture turns on
# --------------------------------------------------------------------------


def test_coordinated_attack_preserves_apparent_resistance(clean, rng):
    """Scaling V and I together leaves V/I untouched.

    This is the attack README.md Section 6 calls the strongest adversary, and the
    test states plainly why an Ohm's-law check alone cannot catch it.
    """
    spec = AttackSpec(AttackFamily.COORDINATED, ATTACKABLE_CHANNELS,
                      magnitude=0.1, sign=1, respect_limits=False)
    inj = inject(clean, WINDOW, spec, rng)
    big = inj.clean["current_A"].abs() > 0.5      # V/I is noise near zero current
    r_before = (inj.clean["voltage_V"] / inj.clean["current_A"])[big]
    r_after = (inj.corrupted["voltage_V"] / inj.corrupted["current_A"])[big]
    assert np.allclose(r_before, r_after)


def test_coordinated_attack_still_breaks_charge_balance(clean, rng):
    """...and this is the crack M4 has to get in through.

    Charge throughput is the integral of the scaled current, so it moves by the
    gain, while the capacity trajectory the attacker cannot reach does not. If
    this test ever fails, the coordinated attack has become undetectable by
    physics and the central claim of the project needs revisiting.
    """
    spec = AttackSpec(AttackFamily.COORDINATED, ATTACKABLE_CHANNELS,
                      magnitude=0.1, sign=1, respect_limits=False)
    inj = inject(clean, WINDOW, spec, rng)
    q_before = np.trapezoid(inj.clean["current_A"], inj.clean["time_s"])
    q_after = np.trapezoid(inj.corrupted["current_A"], inj.corrupted["time_s"])
    assert not np.isclose(q_before, q_after, rtol=1e-6)
    assert np.isclose(q_after, q_before * 1.1, rtol=1e-9)


# --------------------------------------------------------------------------
# Plausibility
# --------------------------------------------------------------------------


def test_respect_limits_keeps_the_attack_inside_the_cell_envelope(clean, rng):
    """An out-of-range injection is caught by a range check, for free.

    Reporting a detection rate that includes those is reporting the range
    check, not the detector, so the default is to stay inside.
    """
    spec = AttackSpec(AttackFamily.BIAS, ("voltage_V",), magnitude=50.0, sign=1)
    inj = inject(clean, WINDOW, spec, rng)
    assert inj.corrupted["voltage_V"].max() <= clean["voltage_V"].max() + 1e-9

    loud = inject(clean, WINDOW,
                  AttackSpec(AttackFamily.BIAS, ("voltage_V",), magnitude=50.0,
                             sign=1, respect_limits=False), rng)
    assert loud.corrupted["voltage_V"].max() > clean["voltage_V"].max()


def test_missing_channel_is_a_no_op_not_a_crash(rng):
    """CALCE has no temperature. A thermal attack on it must not be labelled.

    Sweeping (dataset x attack) hits this combination on every run, and the
    wrong behaviour is not a crash - it is silently emitting an unchanged
    window with an "attacked" label.
    """
    df = synthetic()
    df["temperature_C"] = np.nan
    inj = inject(df, WINDOW, AttackSpec(AttackFamily.BIAS, ("temperature_C",)), rng)
    assert not inj.record["applied"]
    assert inj.record["n_altered"] == 0
    assert available_channels(df) == ("voltage_V", "current_A")


def test_constant_placeholder_columns_are_not_attackable():
    """CALCE's Internal_Resistance is an all-zero int8 placeholder.

    Anything constant is treated the same way: it carries no signal, so an
    injection into it is unmeasurable and its scale is undefined.
    """
    df = synthetic()
    df["temperature_C"] = 25.0
    assert "temperature_C" not in available_channels(df)


def test_robust_scale_never_returns_zero():
    assert robust_scale(pd.Series([1.0, 1.0, 1.0])) == 1.0
    assert robust_scale(pd.Series([0.0, 0.0])) == 1.0
    assert robust_scale(pd.Series([], dtype="float64")) == 1.0


def test_cell_stats_are_computed_over_the_whole_cell(clean):
    """Per-window scales would make `magnitude` mean a different thing per window."""
    stats = CellStats(clean)
    assert stats.scale["voltage_V"] == robust_scale(clean["voltage_V"])
    assert stats.lo["voltage_V"] == clean["voltage_V"].min()


# --------------------------------------------------------------------------
# The plan and the corpus
# --------------------------------------------------------------------------


def test_default_plan_covers_every_family():
    families = {s.family for s in default_plan()}
    assert families == set(AttackFamily)


def test_default_plan_keeps_gain_errors_realistic():
    """A 4x spread bias is plausible; a 4x gain error is not.

    The fractional families are swept over the same relative range, compressed,
    so one `magnitudes=` argument drives the whole sweep without producing
    voltages no BMS would ever accept.
    """
    for s in default_plan():
        if s.family in {AttackFamily.SCALING, AttackFamily.COORDINATED}:
            assert 0 < s.magnitude <= 0.25
        if s.family in {AttackFamily.MASK, AttackFamily.DROPOUT,
                        AttackFamily.STUCK_AT}:
            assert 0 < s.magnitude <= 1.0


def test_noise_is_labelled_a_sensor_fault():
    """Precision loss is what failing hardware looks like, not falsification.

    It sits with drift, dropout and stuck-at for the same reason those three do:
    an attacker who wants to hide picks the failure mode a maintenance log would
    shrug at.
    """
    assert AttackSpec(AttackFamily.NOISE).verdict is Verdict.SENSOR_FAULT


def test_verdict_never_claims_genuine():
    """Genuine degradation is measured, not simulated - that is Tier C's job.

    A corpus built here has no `genuine` class in it at all. Training M4 on it
    alone yields a detector that has never seen a real ageing cell and will
    flag every one, which is the failure mode README.md Section 5 and
    Ref Docs/Academic_Defense_Guide.md Q2 call the number reviewers will scrutinise hardest.
    """
    verdicts = {s.verdict for s in default_plan()}
    assert Verdict.GENUINE not in verdicts
    assert verdicts == {Verdict.INJECTED, Verdict.SENSOR_FAULT}


# --------------------------------------------------------------------------
# Against the real corpus - skipped when it is not attached
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def src() -> DataSource:
    try:
        return DataSource.auto()
    except FileNotFoundError as e:
        pytest.skip(str(e))


def test_tier_f_cells_excludes_xjtu_batches_1_to_4(src):
    """XJTU is registered Tier V; only Batch-5 is re-tiered to F per cell."""
    cells = tier_f_cells(src)
    assert cells
    xjtu = [c for c in cells if c.dataset_id == "XJTU"]
    assert xjtu, "no XJTU random-walk cells reached the attack corpus"
    assert all("Batch-5" in c.paths[0] for c in xjtu)
    assert {c.dataset_id for c in cells} <= set(("CALCE_DYNAMIC", "NASA_RANDOM",
                                                 "XJTU"))


def test_corpus_is_paired_and_labelled(src):
    cells = tier_f_cells(src)[:2]
    specs = [AttackSpec(AttackFamily.BIAS, ("voltage_V",), magnitude=m)
             for m in (0.5, 2.0)]
    samples, manifest = build_corpus(src, cells, specs, windows_per_cell=2,
                                     window_length=256, max_rows=50_000)
    assert not manifest.empty
    assert set(manifest["trust_tier"].dropna()) == {"F"}

    clean = manifest[manifest["family"] == "none"]
    attacked = manifest[manifest["family"] != "none"]
    assert len(clean) > 0 and len(attacked) == 2 * len(clean)
    # every attacked window has its untouched twin under the same pair_id
    assert set(attacked["pair_id"]) <= set(clean["pair_id"])
    assert samples.groupby("window_id").size().eq(256).all()
