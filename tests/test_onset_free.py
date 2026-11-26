"""Onset-free diagnosis features, onset localisation and voltage repair."""
import numpy as np

from battery_loader.detect import ARX, history_reference
from battery_loader.onset_free import blind_features, localize_onset, repair_voltage
from battery_loader.twin import fit_twin


def _cycle(n=600, dt=5.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    i = np.where(t < 1500.0, 3.0, -2.0) + 0.3 * np.sin(t / 50.0)
    q = np.cumsum(i) * dt / 3600.0
    v = 3.4 + 0.4 * q + 0.04 * i + 0.0005 * rng.standard_normal(n)
    return t, v, i


def test_localize_finds_a_step_and_returns_zero_for_a_shift_from_the_start():
    z = np.zeros(1000)
    z[600:] = 8.0
    assert abs(localize_onset(z) - 600) <= 20
    assert localize_onset(np.full(1000, 8.0)) == 0


def test_repair_brings_a_biased_voltage_back_to_the_truth():
    hist = [_cycle(seed=1), _cycle(seed=2)]
    tw = fit_twin(hist, hysteresis=False)
    ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
    t, v, i = _cycle(seed=3)
    vv = v.copy()
    vv[360:] += 0.05                      # 50 mV bias from 60 % of the cycle
    rep, s = repair_voltage(tw, ref, t, vv, i)
    assert abs(s - 360) <= 25
    span = slice(360, None)
    assert np.sqrt(np.mean((rep[span] - v[span]) ** 2)) < 0.35 * np.sqrt(np.mean((vv[span] - v[span]) ** 2))


def test_blind_features_see_a_bias_and_a_freeze():
    hist = [_cycle(seed=1), _cycle(seed=2)]
    tw = fit_twin(hist, hysteresis=False)
    t, v, i = _cycle(seed=3)
    clean = blind_features(tw, hist, t, v, i)
    biased = blind_features(tw, hist, t, v + 0.03, i)
    frozen = v.copy()
    frozen[300:] = frozen[299]
    fr = blind_features(tw, hist, t, frozen, i)
    assert biased["bf_shift_mV"] - clean["bf_shift_mV"] > 25
    assert fr["bf_flat_delta"] > 0.4 > clean["bf_flat_delta"]


def test_debias_and_detrend_remove_a_bias_and_a_drift():
    hist = [_cycle(seed=1), _cycle(seed=2)]
    tw = fit_twin(hist, hysteresis=False)
    ref = history_reference(tw, ARX.fit(hist), hist, "none", ekf=False)
    t, v, i = _cycle(seed=3)
    span = slice(300, None)

    def rms(x):
        return float(np.sqrt(np.mean((x[span] - v[span]) ** 2)))
    vb = v.copy()
    vb[300:] += 0.04
    assert rms(repair_voltage(tw, ref, t, vb, i, "debias")[0]) < 0.3 * rms(vb)    # one 20-sample block of lag
    vd = v.copy()
    vd[300:] += np.linspace(0.0, 0.06, len(v) - 300)
    assert rms(repair_voltage(tw, ref, t, vd, i, "detrend")[0]) < 0.35 * rms(vd)
