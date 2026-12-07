"""Tests for the pure helpers of icebox_step1.snap."""

import pytest
from rasterio import Affine

from icebox_step1 import snap
from icebox_step1.snap import centres_on_grid, pass_name

SLICE_A = "S1B_EW_GRDM_1SDH_20190405T083939_20190405T084043_015580_01D642_AAAA"
SLICE_B = "S1B_EW_GRDM_1SDH_20190405T084043_20190405T084143_015580_01D642_BBBB"
SLICE_OTHER_DATATAKE = "S1B_EW_GRDM_1SDH_20190405T084043_20190405T084143_015580_01D999_CCCC"


def test_pass_name_uses_first_slice_start() -> None:
    """The name carries the earliest slice start, whatever the input order."""
    assert pass_name([SLICE_B, SLICE_A]) == "S1B_20190405T083939_01D642"


def test_pass_name_rejects_mixed_datatakes() -> None:
    """Slices of different datatakes must not form one pass."""
    with pytest.raises(AssertionError):
        pass_name([SLICE_A, SLICE_OTHER_DATATAKE])


def test_centres_on_grid() -> None:
    """Pixel centres at 50 m offsets from the corner are on the 100 m grid."""
    assert centres_on_grid(Affine(100.0, 0, 1_000_000.0 - 50.0, 0, -100.0, 500_000.0 + 50.0))
    assert not centres_on_grid(Affine(100.0, 0, 1_000_000.0, 0, -100.0, 500_000.0))


def test_find_pass_priority_and_qc(tmp_path) -> None:
    """The run folder wins over the precomputed folder; missing passes give None."""
    run, ready = tmp_path / "run", tmp_path / "ready"
    run.mkdir()
    ready.mkdir()
    for folder, name in ((run, "A"), (ready, "A"), (ready, "B")):
        (folder / f"{name}_g0_3413.tif").write_bytes(b"x")
        (folder / f"{name}_qc.json").write_text(f'{{"name": "{name}"}}', encoding="utf-8")
    dirs = [run, ready]
    assert snap.find_pass("A", dirs) == run / "A_g0_3413.tif"
    assert snap.find_pass("B", dirs) == ready / "B_g0_3413.tif"
    assert snap.find_pass("C", dirs) is None
    qc = snap.collect_qc_for(["A", "B", "C", "A"], dirs)
    assert qc["name"].tolist() == ["A", "B"]
    assert qc["folder"].tolist() == [str(run), str(ready)]
