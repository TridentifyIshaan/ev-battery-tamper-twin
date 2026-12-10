"""HUST and XJTU raw-to-Parquet converters, on synthetic files shaped like the releases."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import convert_hust  # noqa: E402
import convert_xjtu  # noqa: E402
from battery_loader.loader import list_cells, load_cell  # noqa: E402
from battery_loader.sources import DirectorySource  # noqa: E402


def _hust_cycle(n, cyc):
    t = np.arange(n) * 5.0
    return pd.DataFrame({
        "Status": ["CC charge"] * n, "Cycle number": cyc, "Current (mA)": np.full(n, 1100.0),
        "Voltage (V)": np.linspace(3.0, 3.6, n), "Capacity (mAh)": t * 1100 / 3600, "Time (s)": t,
    })


def test_hust_roundtrip(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rec = {"1-1": {"data": {1: _hust_cycle(10, 1), 2: _hust_cycle(12, 2)}, "rul": {1: 5, 2: 4}}}
    with (raw / "1-1.pkl").open("wb") as fh:
        pickle.dump(rec, fh)
    assert convert_hust.main(["--raw", str(raw), "--out", str(tmp_path)]) == 0
    out = pd.read_parquet(tmp_path / "Datasets/HUST/1-1/data.parquet")
    assert len(out) == 22 and "Current (mA)" in out
    summ = pd.read_parquet(tmp_path / "Datasets/HUST/1-1/summary.parquet")
    assert summ["rul"].tolist() == [5, 4]
    src = DirectorySource(tmp_path)
    (cell,) = list_cells(src, "HUST")
    df = load_cell(src, cell)
    assert cell.cell_id == "1-1"
    assert df["current_A"].iloc[0] == pytest.approx(1.1)
    assert df["capacity_Ah"].max() == pytest.approx(55 * 1.1 / 3600)
    # a second run compared with the first finds no difference
    assert convert_hust.main(["--raw", str(raw), "--out", str(tmp_path / "again"),
                              "--compare", str(tmp_path)]) == 0


def test_xjtu_roundtrip(tmp_path):
    from scipy.io import savemat
    raw = tmp_path / "raw" / "Batch-1"
    raw.mkdir(parents=True)
    cyc = np.zeros(2, dtype=[(f, object) for f in
                             ["relative_time_min", "voltage_V", "current_A", "capacity_Ah",
                              "temperature_C", "description"]])
    for i, n in enumerate((8, 6)):
        cyc[i] = (np.arange(n) / 60.0, np.linspace(3.0, 4.2, n), np.full(n, 2.0),
                  np.linspace(0, 0.1, n), np.full(n, 25.0), "charge")
    savemat(raw / "2C_battery-1.mat", {"data": cyc})
    assert convert_xjtu.main(["--raw", str(tmp_path / "raw"), "--out", str(tmp_path)]) == 0
    out = pd.read_parquet(tmp_path / "Datasets/XJTU/Batch-1/2C_battery-1/data.parquet")
    assert len(out) == 14 and "description" not in out and "cycle" not in out
    src = DirectorySource(tmp_path)
    (cell,) = list_cells(src, "XJTU")
    df = load_cell(src, cell)
    assert cell.cell_id == "2C_battery-1"
    assert df["time_s"].iloc[1] == pytest.approx(1.0)
    assert df["temperature_C"].iloc[0] == pytest.approx(25.0)
