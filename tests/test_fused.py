"""Fused open-loop detector: one false-alarm budget over several components, and the archive repeat check."""
import numpy as np
import pandas as pd

from battery_loader.adaptive import RepeatArchive
from battery_loader.fused import calibrate


def _clean(n=20000, seed=0, rho=0.0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 3))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    return pd.DataFrame({"twin": z[:, 0], "soc_check": 5 * z[:, 1] + 3, "repeat": -np.abs(z[:, 2]) * 10})


def test_union_budget_is_met_and_is_tighter_than_bonferroni():
    clean = _clean(rho=0.8)
    det = calibrate(clean, budget=0.01)
    assert det.union_fpr <= 0.01 + 1e-9 and det.union_fpr > 0.009
    assert det.alpha > 0.01 / 3                 # overlap between correlated components leaves room
    fresh = _clean(seed=1, rho=0.8)
    assert abs(det.alarm(fresh).mean() - 0.01) < 0.004


def test_score_ranks_alarms_above_the_budget_level():
    clean = _clean()
    det = calibrate(clean, budget=0.02)
    df = _clean(seed=2)
    s, a = det.score(df), det.alarm(df)
    assert s[a].min() >= -np.log10(det.alpha) - 0.05     # every alarm is in the alpha tail of some component
    assert np.array_equal(a, det.which(df).any(axis=1).to_numpy())


def test_a_component_moving_the_wrong_way_does_not_hide_the_others():
    clean = _clean()
    det = calibrate(clean, budget=0.01)
    att = _clean(seed=4).head(2000).copy()
    att["twin"] += 3.0                                   # the twin sees the attack
    att["repeat"] -= 50.0                                # the repeat score moves away from its alarm side
    from battery_loader.detect import roc_auc
    clean2 = _clean(seed=5).head(2000)
    assert roc_auc(det.score(clean2), det.score(att)) > 0.9


def test_missing_component_is_skipped():
    clean = _clean()
    det = calibrate(clean, budget=0.01)
    df = _clean(seed=3).head(50)
    df["soc_check"] = np.nan
    s = det.score(df)
    assert np.isfinite(s).all()


def test_archive_finds_an_old_replay_the_two_cycle_check_misses():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 3600, 600)
    cycles = [3.6 + 0.4 * np.sin(t / 1200 + 0.01 * k) + 0.003 * rng.standard_normal(len(t)) for k in range(8)]
    arch = RepeatArchive()
    for v in cycles[:6]:
        arch.add(t, v)
    replay = arch.scores(t, cycles[1])          # 5 cycles back
    honest = arch.scores(t, cycles[6])          # a new genuine cycle
    assert replay["distance"] > honest["distance"]
    assert replay["correlation"] > 0.99 > honest["correlation"]
    assert np.isnan(arch.scores(t, cycles[6], upto=0)["distance"])
