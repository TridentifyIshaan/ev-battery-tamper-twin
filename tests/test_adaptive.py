"""Tests for the adaptive attackers (adaptive.py) and the stealth-drift ramp of detect.sequence_scores."""
import numpy as np

from battery_loader import adaptive as ad
from battery_loader.detect import sequence_scores


def _cycle(n=400, dt=5.0, shift=0.0):
    t = np.arange(n) * dt
    i = np.where(t < 1000.0, 3.0, 1.0)
    q = np.cumsum(i) * dt / 3600.0
    v = 3.0 + 0.5 * q / 1.1 + 0.05 * i + shift
    return t, v, i


def _typ():
    q = np.linspace(0.0, 2.0, 50)
    return ad.TypicalCell(q, 3.0 + 0.5 * q / 1.1, 0.05)


def test_ocv_consistent_attack_keeps_the_pair_consistent_with_the_typical_cell():
    t, v, i = _cycle()
    typ = _typ()
    vf, i_f = ad.ocv_consistent_attack(t, v, i, dis_sign=-1.0, eps=0.10, typ=typ)
    assert np.allclose(i_f, 1.10 * i)
    # a cell that follows the typical curve exactly: the falsified pair is exactly consistent
    q_f = np.cumsum(i_f) * 5.0 / 3600.0
    assert np.allclose(vf, typ.v(q_f) + typ.r0 * i_f, atol=2e-3)
    # and the voltage actually changed
    assert np.max(np.abs(vf - v)) > 0.005


def test_ocv_consistent_attack_honours_the_onset():
    t, v, i = _cycle()
    vf, i_f = ad.ocv_consistent_attack(t, v, i, -1.0, 0.05, _typ(), onset=200)
    assert np.allclose(vf[:200], v[:200]) and np.allclose(i_f[:200], i[:200])
    assert not np.allclose(i_f[200:], i[200:])


def test_stretch_returns_the_requested_length_and_endpoints():
    t, v, i = _cycle(300)
    sv, si = ad.stretch((t, v, i), 450)
    assert len(sv) == len(si) == 450
    assert np.isclose(sv[0], v[0]) and np.isclose(sv[-1], v[-1])


def test_repeat_score_is_zero_for_an_exact_replay_and_lower_for_other_cycles():
    h1, h2 = _cycle(shift=0.0), _cycle(shift=0.02)
    hist = [h1, h2]
    exact = ad.repeat_score(hist, h2[1])
    other = ad.repeat_score(hist, _cycle(shift=0.2)[1])
    assert exact == 0.0 and other < -50.0


def _sequence(n_cycles=8):
    cyc = {}
    for k in range(n_cycles):
        t, v, i = _cycle(shift=0.001 * k)
        cyc[k] = (t, v, i, np.full_like(t, 25.0))
    return cyc


def test_ramp_grows_the_bias_every_attacked_cycle():
    cyc = _sequence()
    kw = {"hysteresis": False}
    clean = {r["position"]: r["oracle"] for r in sequence_scores(cyc, "X/1", None, 0.0, twin_kw=kw)}
    flat = {r["position"]: r["naive"] for r in sequence_scores(cyc, "X/1", "voltage_bias_mV", 5.0, start=4, twin_kw=kw)}
    rows = sequence_scores(cyc, "X/1", "voltage_bias_mV", 5.0, start=4, twin_kw=kw, ramp=5.0)
    ramp = {r["position"]: r["oracle"] for r in rows}
    # with a ramp the oracle score keeps rising after the start and ends above the clean score
    assert ramp[max(ramp)] > clean[max(clean)]
    assert ramp[max(ramp)] > ramp[4]
    assert set(flat) == set(ramp)


def test_recovery_rule_rebaselines_after_a_genuine_lasting_change():
    # a cell whose behaviour changes for good at cycle 6 (genuine, not an attack): the gated twin rejects
    # every later cycle (locked out); the recovery rule accepts the new behaviour after 3 rejections
    rng = np.random.default_rng(0)
    cyc = {}
    for k in range(20):
        t, v, i = _cycle(shift=(0.03 if k >= 6 else 0.0))
        v = v + 0.0005 * rng.standard_normal(len(v))
        cyc[k] = (t, v, i, np.full_like(t, 25.0))
    kw = {"hysteresis": False}
    base = [r["naive"] for r in sequence_scores(cyc, "X/1", None, 0.0, twin_kw=kw)[:3]]
    gate = 3.0 * max(base)
    rows = sequence_scores(cyc, "X/1", None, 0.0, twin_kw=kw, gate_threshold=gate, recover_after=3)
    late = [r for r in rows if r["position"] >= 14]
    assert all(r["gated"] > gate for r in late)                  # locked out
    assert all(r["recover"] <= gate for r in late)               # recovered
    assert sum(r["recovered"] for r in rows) == 1
