"""Per-window SOH labels derived from each dataset's own channels (no corpus needed)."""
import numpy as np
import pandas as pd
import pytest

from battery_loader import sequence_dataset as sd
from battery_loader.schema import CellRef, TrustTier

N_CYC = 40
FADE = np.linspace(1.0, 0.8, N_CYC)          # true SOH 100 % -> 80 %


def _cell_frame(style: str, c0_ah: float = 1.1, discharge_negative: bool = True, seed: int = 0):
    """Synthetic cycling data in the formats of the four Tier V datasets."""
    rng = np.random.default_rng(seed)
    rows = []
    t = 0.0
    q_total = 0.0
    sgn = -1.0 if discharge_negative else 1.0
    for k in range(N_CYC):
        cap = c0_ah * FADE[k]
        i_dis = 2.0
        n_dis = int(round(cap / i_dis * 3600 / 10))     # 10 s samples
        for phase, n_pts, i_mag in (("chg", n_dis, -i_dis), ("dis", n_dis, i_dis)):
            q = 0.0
            for j in range(n_pts):
                cur = sgn * i_mag
                q += abs(cur) * 10 / 3600
                q_total += abs(cur) * 10 / 3600
                frac = j / max(n_pts - 1, 1)
                v = 3.0 + 1.0 * frac if phase == "chg" else 4.0 - 1.0 * frac
                rows.append((t, v + rng.normal(0, 1e-3), cur, 25.0, q, k + 1))
                t += 10.0
    df = pd.DataFrame(rows, columns=["time_s", "voltage_V", "current_A", "temperature_C", "cap_step", "cycle_index"])
    if style == "hust":            # cycle number + per-step capacity
        df["capacity_Ah"] = df["cap_step"]
    elif style == "stanford":      # cycle number + capacity, no time column
        df["capacity_Ah"] = df["cap_step"]
        df["time_s"] = np.nan
    elif style == "xjtu":          # no cycle column, capacity present
        df["capacity_Ah"] = df["cap_step"]
        df["cycle_index"] = np.nan
    elif style == "farasis":       # only V, I, T
        df["capacity_Ah"] = np.nan
        df["cycle_index"] = np.nan
        df["time_s"] = np.nan
    return df.drop(columns=["cap_step"])


@pytest.mark.parametrize("style", ["hust", "stanford", "xjtu", "farasis"])
@pytest.mark.parametrize("discharge_negative", [True, False])
def test_soh_tracks_fade_for_every_dataset_format(style, discharge_negative):
    df = _cell_frame(style, discharge_negative=discharge_negative)
    soh, reason = sd.derive_soh_series(df)
    assert soh is not None, reason
    assert len(soh) == len(df)
    first = soh[: len(df) // N_CYC]
    last = soh[-len(df) // N_CYC:]
    assert np.median(first) == pytest.approx(100.0, abs=3.0)
    assert np.median(last) == pytest.approx(80.0, abs=3.0)
    assert np.all(np.diff(pd.Series(soh).rolling(500, min_periods=1).median().to_numpy()[::500]) <= 0.5)


def test_label_does_not_depend_on_nominal_capacity():
    a, _ = sd.derive_soh_series(_cell_frame("hust", c0_ah=1.1))
    b, _ = sd.derive_soh_series(_cell_frame("hust", c0_ah=2.0))
    assert np.median(a[-200:]) == pytest.approx(np.median(b[-200:]), abs=1.0)


def test_cell_without_aging_information_is_rejected():
    df = _cell_frame("hust").iloc[:300]          # less than one complete cycle
    soh, reason = sd.derive_soh_series(df)
    assert soh is None and "complete discharge cycle" in reason


def test_extract_cell_windows_returns_per_window_labels(monkeypatch):
    df = _cell_frame("xjtu")
    monkeypatch.setattr(sd, "load_cell", lambda src, cell, columns=None: df.copy())
    cell = CellRef("XJTU", "x1", meta={"trust_tier": TrustTier.VALIDATION})
    w, labels, _ = sd.extract_cell_windows(None, cell, win_len=128, windows_per_cell=30, seed=0)
    assert w.shape == (30, 128, 4) and labels.shape == (30,)
    assert labels.max() - labels.min() > 10            # windows across the life differ
    assert 75 < labels.min() and labels.max() < 105


def test_extract_cell_windows_reports_reason(monkeypatch):
    monkeypatch.setattr(sd, "load_cell", lambda src, cell, columns=None: _cell_frame("hust").iloc[:300])
    cell = CellRef("HUST", "h1", meta={"trust_tier": TrustTier.VALIDATION})
    with pytest.raises(ValueError, match="no SOH label"):
        sd.extract_cell_windows(None, cell, win_len=128, raise_errors=True)
    w, labels, _ = sd.extract_cell_windows(None, cell, win_len=128)
    assert len(w) == 0 and len(labels) == 0
