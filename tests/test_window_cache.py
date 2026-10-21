"""build_m2_window_cache: parallel extraction, manifests and cache reuse (no corpus needed)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from battery_loader import sequence_dataset as sd
from battery_loader.schema import CellRef

WIN = 16


@pytest.fixture
def fake_extract(monkeypatch):
    calls = []

    def _extract(src, cell, win_len=512, windows_per_cell=25, stride=None, seed=42, raise_errors=False):
        calls.append(str(cell))
        rng = np.random.default_rng(seed)
        k = int(cell.cell_id[1:]) % 3 + 1          # 1-3 windows, deterministic per cell
        return rng.standard_normal((k, win_len, 4)).astype(np.float32), 80.0 + k, 0.0

    monkeypatch.setattr(sd, "extract_cell_windows", _extract)
    return calls


def _splits(n_train=9, n_val=3, n_test=3):
    def mk(lo, hi):
        return [CellRef("Fake", f"c{i}") for i in range(lo, hi)]
    return SimpleNamespace(train=mk(0, n_train), val=mk(n_train, n_train + n_val),
                           test=mk(n_train + n_val, n_train + n_val + n_test))


def _build(out, **kw):
    return sd.build_m2_window_cache(src=None, splits=kw.pop("splits", _splits()), out_dir=out, win_len=WIN,
                                    train_windows_per_cell=3, eval_windows_per_cell=2, verbose=False, **kw)


def test_parallel_matches_sequential(tmp_path, fake_extract):
    seq = _build(tmp_path / "a", n_workers=1)
    par = _build(tmp_path / "b", n_workers=4)
    for ds_s, ds_p in zip(seq[:3], par[:3]):
        assert len(ds_s) == len(ds_p)
        for k in range(len(ds_s)):
            np.testing.assert_array_equal(ds_s[k][0].numpy(), ds_p[k][0].numpy())


def test_manifest_written_and_cache_reused_from_input_dir(tmp_path, fake_extract):
    first = tmp_path / "previous_run" / "m2_phase2"
    _build(first)
    manifest = json.loads((first / sd.CACHE_MANIFEST).read_text())
    assert manifest["train_cells"][0] == "Fake/c0"

    fake_extract.clear()
    out = tmp_path / "new_run"
    tr, va, te, _ = _build(out, cache_dirs=[tmp_path / "previous_run"])
    assert fake_extract == []                       # nothing re-extracted
    assert all((out / f).is_file() for f in (*sd.CACHE_FILES, sd.CACHE_MANIFEST))
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0


def test_cache_from_different_split_is_ignored(tmp_path, fake_extract):
    old = tmp_path / "old"
    _build(old, splits=_splits(n_train=6))
    fake_extract.clear()
    _build(tmp_path / "new", cache_dirs=[old])
    assert fake_extract                             # mismatched manifest -> rebuilt


def test_unreadable_cell_is_reported_not_silent(tmp_path, monkeypatch, capsys):
    def _extract(src, cell, win_len=512, windows_per_cell=25, stride=None, seed=42, raise_errors=False):
        if cell.cell_id == "c1":
            raise ValueError("No match for FieldRef.Name(test_time)")
        return np.ones((2, win_len, 4), dtype=np.float32), 90.0, 0.0

    monkeypatch.setattr(sd, "extract_cell_windows", _extract)
    sd.build_m2_window_cache(src=None, splits=_splits(), out_dir=tmp_path, win_len=WIN,
                             train_windows_per_cell=2, eval_windows_per_cell=2, verbose=True, n_workers=2)
    out = capsys.readouterr().out
    assert "SKIPPED: ValueError: No match for FieldRef.Name(test_time)" in out
    assert "1 of 9 cells skipped" in out


def test_read_parquet_ignores_missing_columns():
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from battery_loader.adapters import _read_parquet

    buf = io.BytesIO()
    pq.write_table(pa.table({"voltage": [3.7, 3.6], "current": [1.0, -1.0]}), buf)
    src = SimpleNamespace(open=lambda path: io.BytesIO(buf.getvalue()))
    df = _read_parquet(src, "cell.parquet", columns=["voltage", "current", "test_time"])
    assert list(df.columns) == ["voltage", "current"]


def test_old_or_manifestless_cache_is_rebuilt(tmp_path, fake_extract):
    old = tmp_path / "old"
    _build(old)
    m = json.loads((old / sd.CACHE_MANIFEST).read_text())
    m["version"] = 1                                   # cache from before the Stanford fix
    (old / sd.CACHE_MANIFEST).write_text(json.dumps(m))
    fake_extract.clear()
    _build(tmp_path / "new1", cache_dirs=[old])
    assert fake_extract

    (old / sd.CACHE_MANIFEST).unlink()                 # cache with no manifest at all
    fake_extract.clear()
    _build(tmp_path / "new2", cache_dirs=[old])
    assert fake_extract
