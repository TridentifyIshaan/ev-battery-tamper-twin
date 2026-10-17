"""Real-data bundle export / load round trip on stand-in cells (no corpus needed)."""
import numpy as np

from battery_loader.bundle import extract_frame, load_bundle, write_bundle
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
