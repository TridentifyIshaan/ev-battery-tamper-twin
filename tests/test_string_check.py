"""Tests for the cross-cell consistency checks on a simulated string (string_check.py)."""
import numpy as np
import pandas as pd

from battery_loader import string_check as sc


def _cell_cycle(dur_s, i_profile, shift_v=0.0, dt=5.0):
    t = np.arange(0.0, dur_s, dt)
    i = i_profile(t)
    q = np.cumsum(i) * dt / 3600.0
    v = 3.2 + 0.4 * q / 1.1 + 0.02 * i + shift_v
    return t, v, i


def _profile(t):
    return np.where(t < 400.0, 5.0, 1.0)


def _streams(n_cells=6, n_cycles=4, runs=False):
    rows = []
    for c in range(n_cells):
        for k in range(n_cycles):
            # cycles differ a little in length, cells in the later stage of the profile
            t, v, i = _cell_cycle(700.0 + 5.0 * k, lambda x, c=c: np.where(x < 400.0, 5.0, 1.0 + 0.3 * c), 0.001 * c)
            rows.append(pd.DataFrame({"cell": f"HUST/1-{c}", "cycle": k, "time_s": t, "voltage_V": v,
                                      "current_A": i, "temperature_C": 25.0}))
    return pd.concat(rows, ignore_index=True)


def test_window_is_the_identical_current_prefix():
    parts = [_cell_cycle(700.0, lambda x, c=c: np.where(x < 400.0, 5.0, 1.0 + 0.3 * c)) for c in range(4)]
    t, v, i, window = sc.build_string_cycle(parts)
    assert v.shape == (len(t), 4)
    assert 390.0 <= window <= 410.0
    assert np.allclose(i, 5.0)


def test_window_too_short_returns_none():
    parts = [_cell_cycle(700.0, lambda x, c=c: np.where(x < 100.0, 5.0, 1.0 + 0.5 * c)) for c in range(4)]
    assert sc.build_string_cycle(parts, min_s=300.0) is None


def test_pick_members_takes_all_test_cells_and_nearest_life():
    groups = {"1": [f"HUST/1-{k}" for k in range(8)], "2": ["HUST/2-0", "HUST/2-1"]}
    life = {c: 100.0 * int(c.split("-")[1]) for cs in groups.values() for c in cs}
    out = sc.pick_members(groups, life, test=["HUST/1-5", "HUST/1-6", "HUST/2-0"], n_cells=6)
    assert [g for g, _, _ in out] == ["1"]            # group 2 has too few cells
    _, members, targets = out[0]
    assert set(targets) == {"HUST/1-5", "HUST/1-6"} and set(targets) <= set(members) and len(members) == 6


def test_sliding_members_are_windows_over_cycle_life():
    cells = [f"HUST/4-{k}" for k in range(8)]
    life = {c: float(k) for k, c in enumerate(cells)}
    wins = sc.sliding_members(cells, life, n_cells=6)
    assert len(wins) == 3 and wins[0] == cells[:6] and wins[-1] == cells[2:]


def test_string_sum_sees_voltage_attacks_but_not_current_attacks():
    s = _streams()
    members = sorted(s.cell.unique())
    rows = sc.evaluate_string(s, members, members[:2], twin_kw={"hysteresis": False}, max_eval_cycles=2,
                              modes=("start",), string_id="t")
    df = pd.DataFrame(rows)
    assert len(df) > 0 and set(df["mode"]) == {"clean", "start"}
    clean = df[df["mode"] == "clean"]["string_sum"].max()
    bias = df[df["attack"] == "voltage_bias_mV"]["string_sum"].min()
    gain = df[df["attack"] == "current_gain_pct"]["string_sum"].max()
    assert bias > 5 * max(clean, 1.0)             # a cell-channel bias breaks the string sum
    assert gain < 5 * max(clean, 1.0)             # a shared current error does not
    rewritten = df[df["attack"] == "coordinated_pct, pack frame rewritten"]["string_sum"].max()
    independent = df[df["attack"] == "coordinated_pct, pack sensor independent"]["string_sum"].min()
    assert independent > rewritten
    assert {"string_sum@0mV", "string_sum@10mV", "string_sum@50mV"} <= set(df.columns)
