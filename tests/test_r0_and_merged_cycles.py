"""Merged-cycle filter for SoH labels and the bounded / regularised R0 of the cell twin."""
import numpy as np
import pandas as pd

from battery_loader.soh_curves import cycle_soh, merged_cycles, reference_capacity
from battery_loader.twin import fit_twin, r0_index


def _cycles(caps, durs, cell="A/1"):
    n = len(caps)
    return pd.DataFrame({"cell": cell, "cycle": np.arange(n), "capacity": caps, "duration_s": durs,
                         "complete": True})


def test_merged_cycle_is_flagged_and_has_no_soh():
    caps = [1.03, 1.03, 1.03, 2.03] + [1.0] * 12
    durs = [15400.0] * 3 + [23400.0] + [11200.0] * 12
    c = _cycles(caps, durs)
    flag = merged_cycles(c)
    assert flag.tolist() == [False, False, False, True] + [False] * 12
    soh = cycle_soh(c)
    assert np.isnan(soh.iloc[3]) and soh.dropna().max() < 105.0


def test_reference_capacity_ignores_merged_cycle():
    caps = [1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    durs = [100.0, 200.0, 200.0, 200.0] + [100.0] * 10
    c = _cycles(caps, durs)
    assert merged_cycles(c).sum() == 3
    assert reference_capacity(c).iloc[0] == 1.0


def test_genuine_capacity_change_is_not_flagged():
    caps = np.linspace(1.0, 0.8, 30)          # ordinary fade, same durations
    assert not merged_cycles(_cycles(caps, np.full(30, 100.0))).any()


def _synthetic(r0=0.05, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2):
        t = np.arange(0, 3600, 5.0)
        i = np.where(t < 1800, -1.0, 1.0) + 0.2 * rng.standard_normal(len(t))
        q = np.cumsum(i * 5) / 3600
        out.append((t, 3.6 + 0.5 * q + r0 * i + 0.002 * rng.standard_normal(len(t)), i))
    return out


def test_r0_options_off_reproduce_the_plain_fit():
    cyc = _synthetic()
    a = fit_twin(cyc, hysteresis=False)
    b = fit_twin(cyc, hysteresis=False, r0_min=0.0)        # bound not active (R0 > 0)
    assert np.allclose(a.coef, b.coef)


def test_r0_bound_and_prior():
    cyc = _synthetic(r0=-0.02)                              # data asking for a negative R0
    r = r0_index(20, False, False)
    free = fit_twin(cyc, hysteresis=False)
    assert free.coef[r] < 0
    bounded = fit_twin(cyc, hysteresis=False, r0_min=0.0)
    assert bounded.coef[r] == 0.0 and bounded.info["r0_at_bound"]
    pulled = fit_twin(_synthetic(), hysteresis=False, r0_prior=0.2, r0_weight=100.0)
    assert abs(pulled.coef[r] - 0.2) < 0.01
    assert r0_index(20, True, False) == 40 and r0_index(20, False, True) is None
