"""Real-data bundle export / load round trip on stand-in cells (no corpus needed)."""
import numpy as np

from battery_loader.bundle import extract_frame, load_bundle, pick_runs, write_bundle
from battery_loader.standin import FORMATS, standin_corpus


def test_bundle_round_trip(tmp_path):
    frames, splits = standin_corpus(cells_per_dataset=3, n_cycles=20)
    results = [extract_frame(df, name, name.split("/")[0], next(s for s, cs in splits.items() if name in cs))
               for name, df in frames.items()]
    manifest = write_bundle(results, splits, tmp_path)
    b = load_bundle(tmp_path)
    assert set(b.cycles["dataset"]) == set(FORMATS)
    assert len(b.cycles) == len(b.chg) == len(b.dis) == 12 * 20
    assert b.manifest["splits"]["test"] == splits["test"] and len(manifest["audit"]) == 12
    # SOH from the per-cycle capacities falls from ~100 % to ~80 % in every cell
    for cell, c in b.cycles.groupby("cell"):
        soh = 100 * c["capacity"] / c.loc[c["complete"], "capacity"].iloc[:5].median()
        assert abs(soh.iloc[0] - 100) < 3 and 75 < soh.iloc[-1] < 86, cell
    assert np.isfinite(b.chg).any(axis=1).mean() > 0.9          # every cycle has a charge curve
    assert set(b.streams.columns) >= {"cell", "cycle", "time_s", "voltage_V", "current_A", "temperature_C"}
    assert b.streams.groupby("cell")["cycle"].nunique().min() >= 5


def test_stanford_time_is_rebuilt():
    frames, _ = standin_corpus(cells_per_dataset=1, n_cycles=10)
    r = extract_frame(frames["Stanford/standin_00"], "Stanford/standin_00", "Stanford", "train")
    assert r.audit["time_source"] == "rebuilt_from_capacity"
    assert np.all(np.diff(r.streams["time_s"].to_numpy()) >= 0)


def test_qv_curve_ignores_row_order():
    from battery_loader.bundle import qv_curve
    grid = np.linspace(2.8, 3.6, 17)
    v = np.linspace(3.5, 2.9, 200)                      # discharge in time order
    q = np.linspace(0, 1.0, 200)
    a = qv_curve(v, q, grid, rising=False)
    b = qv_curve(v[::-1], q[::-1], grid, rising=False)  # same points stored by ascending voltage
    np.testing.assert_allclose(a, b, equal_nan=True)
    assert np.isfinite(a).sum() >= 12


def test_relative_step_clock_is_stitched():
    import pandas as pd
    from battery_loader.bundle import reconstruct_time
    t = np.r_[np.arange(0, 100, 10.0), np.arange(0, 50, 10.0)]   # clock restarts at a new step
    tt, src = reconstruct_time(pd.DataFrame({"time_s": t}))
    assert src == "recorded_stitched" and np.all(np.diff(tt) > 0)


def test_pulse_charges_do_not_split_cycles():
    import pandas as pd
    from battery_loader.sequence_dataset import segment_cycles
    cur, volt = [], []
    for k in range(6):                                   # 6 real cycles, each discharge with regen pulses
        cur += [2.0] * 200
        volt += list(np.linspace(3.0, 4.2, 200))
        dis = np.full(300, -2.0 * 0.9 ** 0)
        dis[50:55] = dis[150:155] = 1.0                  # brief regenerative charge pulses
        cur += list(dis)
        volt += list(np.linspace(4.1, 3.0, 300))
    df = pd.DataFrame({"current_A": cur, "voltage_V": volt})
    loose, _ = segment_cycles(df)
    strict, _ = segment_cycles(df, min_charge_frac=0.3)
    assert len(np.unique(loose.cycle_id)) > 6
    assert len(np.unique(strict.cycle_id)) == 6


def test_pick_runs_prefers_consecutive_blocks():
    complete = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 20, 21, 22, 23, 24, 25, 30, 31, 32, 33])
    runs = pick_runs(complete, n_runs=3, run_len=4)
    assert len(runs) == 3
    assert all(r[-1] - r[0] == 3 for r in runs)                     # strictly consecutive cycle numbers
    flat = [k for r in runs for k in r]
    assert len(flat) == len(set(flat))                                # no overlap
    assert runs[0][0] < 10 and runs[-1][-1] >= 30                     # spread over the life
    assert pick_runs(np.array([3, 7, 9]), 2, 5) == [[3, 7, 9]]       # short cell: everything
    assert pick_runs(np.array([], dtype=int), 2, 5) == []


def test_runs_export_numbers_consecutive_blocks():
    frames, _ = standin_corpus(cells_per_dataset=1, n_cycles=30)
    name = "HUST/standin_00"
    r = extract_frame(frames[name], name, "HUST", "test", n_runs=2, run_len=5)
    assert r.audit["runs"] == 2 and r.audit["runs_strictly_consecutive"]
    per_run = r.streams.groupby("run").cycle.unique()
    assert len(per_run) == 2
    for cyc in per_run:
        assert len(cyc) == 5 and np.all(np.diff(np.sort(cyc)) == 1)
    plain = extract_frame(frames[name], name, "HUST", "test")
    assert "run" not in plain.streams.columns                          # default export unchanged
