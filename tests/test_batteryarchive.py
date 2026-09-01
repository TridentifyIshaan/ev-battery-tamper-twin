"""Battery Archive ingest and de-duplication.

These run without the corpus. The parts worth testing here are the two places
a silent error would survive into training: a header that fails to map (a
channel quietly becomes all-NaN) and a duplicate cell that slips past the
checker (the same cell lands on both sides of a split, or breaks the Tier T
quarantine).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from battery_loader import DATASETS, TrustTier, spec  # noqa: E402

import check_duplicates as dup  # noqa: E402
import ingest_batteryarchive as ing  # noqa: E402

BA_DATASETS = [k for k, v in DATASETS.items() if v.adapter == "batteryarchive"]


# --- registry -------------------------------------------------------------

def test_all_seven_sources_registered():
    assert len(BA_DATASETS) == 8, BA_DATASETS   # 7 new + CALCE_BA pending check


def test_oxford_is_not_ingested_as_a_battery_archive_dataset():
    """Battery Archive's Oxford duplicates Datasets/Oxford. It must not appear
    twice under two ids - that is the whole point of the skip."""
    assert "Oxford" in DATASETS
    assert spec("Oxford").adapter != "batteryarchive"
    assert "BatteryArchive" not in spec("Oxford").cell_glob
    assert ing.source_for(Path("Oxford.zip")) in ing.DUPLICATE_OF_EXISTING


def test_calce_battery_archive_does_not_disturb_the_existing_calce_split():
    """CALCE_OCV is Tier T and CALCE_DYNAMIC is Tier F; that split lives in the
    folder names under Datasets/CALCE. The Battery Archive copy must land
    elsewhere or the quarantine silently changes meaning."""
    assert "Datasets/CALCE/" in spec("CALCE_OCV").cell_glob
    assert "Datasets/CALCE/" in spec("CALCE_DYNAMIC").cell_glob
    assert "BatteryArchive" in spec("CALCE_BA").cell_glob
    assert spec("CALCE_OCV").tier is TrustTier.CALIBRATION
    assert spec("CALCE_DYNAMIC").tier is TrustTier.FIELD


def test_control_tier_grew():
    """Tier C was only SDU and RWTH, the corpus's thinnest partition and the
    false-positive set the M4 claim rests on."""
    control = {k for k, v in DATASETS.items() if v.tier is TrustTier.CONTROL}
    assert {"SDU", "RWTH", "SNL_LFP", "UL_Purdue"} <= control


def test_nothing_declares_expansion():
    """Michigan Expansion was registered Tier T on the strength of an expansion
    channel that its Battery Archive republication does not actually contain -
    the zip is the standard 11-column schema. The capability and the adapter
    branch are kept for the University of Michigan source release; nothing in
    the corpus declares them today."""
    assert not {k for k, v in DATASETS.items() if v.capabilities.expansion}
    assert spec("MichiganExpansion").tier is TrustTier.VALIDATION


@pytest.mark.parametrize("dataset_id,expected", [
    ("SNL_LFP", True), ("SNL_NCA", True), ("SNL_NMC", True),
    ("UL_Purdue", True),
    ("HNEI", False), ("MichiganFormation", False),
    ("MichiganExpansion", False), ("CALCE_BA", False),
])
def test_temperature_flags_match_the_files(dataset_id, expected):
    """Measured off the zips, not taken from Battery Archive's schema docs.
    Every source *declares* both temperature columns; only SNL and UL-Purdue
    populate them. Trusting the header here would hand M1's thermal sub-model a
    column of NaN and fit a plausible, wrong hA."""
    assert spec(dataset_id).capabilities.temperature is expected


# --- header mapping -------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("Test_Time (s)", "Test_Time (s)"),
    ("Test_Time(s)", "Test_Time (s)"),
    ("test_time (s)", "Test_Time (s)"),
    ("Current(A)", "Current (A)"),
    ("Aux_Temperature_1 (C)", "Cell_Temperature (C)"),
    ("Expansion(mm)", "Expansion (mm)"),
])
def test_header_synonyms_normalise(raw, expected):
    rename, unmapped = ing.normalise_headers([raw])
    assert not unmapped
    assert rename.get(raw, raw) == expected


def test_unknown_header_is_reported_not_dropped():
    """An unmapped column must surface in the report. Dropping it silently is
    how a channel disappears between download and training."""
    rename, unmapped = ing.normalise_headers(["Voltage (V)", "Some_New_Channel"])
    assert unmapped == ["Some_New_Channel"]
    assert "Some_New_Channel" not in rename


def test_filename_encodes_the_snl_stressor_matrix():
    cell, kind, meta = ing.parse_cell_name("SNL_18650_LFP_35C_20-80_0.5-2C_b_timeseries")
    assert kind == "timeseries"
    assert cell == "SNL_18650_LFP_35C_20-80_0.5-2C_b"
    assert meta["ambient_C"] == "35"
    assert meta["dod_pct"] == "20-80"
    assert meta["chemistry"] == "LFP"


def test_cycle_file_recognised():
    _, kind, _ = ing.parse_cell_name("HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_a_cycle_data")
    assert kind == "cycle"


@pytest.mark.parametrize("stem,cell,kind", [
    # Michigan Expansion, Michigan Formation and one UL-Purdue cell use the
    # longer "_timeseries_data" suffix. Matching "_timeseries" first would leave
    # "_data" attached and split one cell into two.
    ("MICH_01R_pouch_NMC_25C_0-100_0.2-0.2C_timeseries_data",
     "MICH_01R_pouch_NMC_25C_0-100_0.2-0.2C", "timeseries"),
    ("MICH_01R_pouch_NMC_25C_0-100_0.2-0.2C_cycle_data",
     "MICH_01R_pouch_NMC_25C_0-100_0.2-0.2C", "cycle"),
    ("SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries",
     "SNL_18650_LFP_15C_0-100_0.5-1C_a", "timeseries"),
    ("UL-PUR_CF10DPA_pouch_NCA_25C_0-100_1-1C_n_timeseries_data",
     "UL-PUR_CF10DPA_pouch_NCA_25C_0-100_1-1C_n", "timeseries"),
])
def test_both_timeseries_suffixes_pair_with_their_cycle_file(stem, cell, kind):
    got_cell, got_kind, _ = ing.parse_cell_name(stem)
    assert (got_cell, got_kind) == (cell, kind)


# --- de-duplication -------------------------------------------------------

def _cell(fade: float, n: int = 6000, ncyc: int = 300, q0: float = 1.1,
          vlo: float = 2.5, vhi: float = 4.2, decimate: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    cyc = (np.arange(n) * ncyc // n) + 1
    frac = cyc / ncyc
    df = pd.DataFrame({
        "voltage_V": vlo + (vhi - vlo) * (0.5 + 0.5 * np.sin(np.arange(n) / 50)),
        "capacity_Ah": q0 * (1 - fade * frac ** 1.15) + rng.normal(0, 0.0015, n),
        "cycle_index": cyc,
    })
    return df.iloc[::decimate].reset_index(drop=True)


def test_same_cell_is_caught_through_decimation():
    """The realistic republication: Battery Archive thins the time series, so a
    duplicate has a different row count but the same aging trajectory."""
    a = dup.fingerprint(_cell(0.24, seed=3))
    b = dup.fingerprint(_cell(0.24, seed=3, decimate=5))
    same, reason = dup.matches(a, b)
    assert same, reason


def test_different_cells_of_the_same_type_are_not_confused():
    """Two 18650s with the same nominal window but different aging are two
    cells. An earlier version of this signature matched on nominal specs alone
    and flagged every pair in the corpus."""
    a = dup.fingerprint(_cell(0.18, seed=1))
    b = dup.fingerprint(_cell(0.29, seed=2))
    same, _ = dup.matches(a, b)
    assert not same


def test_identical_nominal_window_alone_is_not_a_match():
    a = dup.fingerprint(_cell(0.20, seed=1, vlo=3.0, vhi=4.2))
    b = dup.fingerprint(_cell(0.35, seed=2, vlo=3.0, vhi=4.2))
    assert a["v_min"] == b["v_min"] and a["v_max"] == b["v_max"]
    assert not dup.matches(a, b)[0]


def test_missing_fade_curve_is_inconclusive_not_clean():
    """No cycle information means we cannot clear the pair. Report it for a
    human rather than passing a possible duplicate through."""
    short = pd.DataFrame({"voltage_V": [3.0, 4.2], "capacity_Ah": [1.1, 1.0],
                          "cycle_index": [np.nan, np.nan]})
    a = dup.fingerprint(short)
    assert a["fade"] is None
    same, reason = dup.matches(a, dup.fingerprint(_cell(0.2, vlo=3.0, vhi=4.2)))
    assert same and "INCONCLUSIVE" in reason
