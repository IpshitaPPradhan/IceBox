"""Tests for raw-file lookup by scene key."""

from pathlib import Path

from icebox_step1 import rawdata as raw

NAME = "S1B_EW_GRDM_1SDH_20190331T051532_20190331T051636_015594_01D3B9_E6A5.SAFE"


def test_nbs_day_folder() -> None:
    """The NBS folder is sat/year/month/day/mode from the slice name."""
    assert raw.nbs_day_folder(Path("/r"), NAME) == Path("/r/S1B/2019/03/31/EW")


def test_locate_matches_other_copy_code_and_reports_missing(tmp_path: Path) -> None:
    """A file with a different copy code is found by scene key; absent slices stay empty."""
    other = NAME.replace("E6A5", "AAAA").replace(".SAFE", ".zip")
    (tmp_path / other).write_bytes(b"x" * 10)
    absent = NAME.replace("20190331T051532", "20190331T000000")
    index = raw.index_raw_dir(tmp_path)
    manifest = raw.locate_slices([NAME, absent], [("local", index)], {})
    assert str(manifest.loc[0, "found_path"]).endswith(other)
    assert "different copy code" in str(manifest.loc[0, "note"])
    assert manifest.loc[1, "found_path"] == ""


def test_index_nbs_days_skips_missing_folders(tmp_path: Path) -> None:
    """Day folders that do not exist are ignored; existing ones are indexed."""
    assert raw.index_nbs_days(tmp_path, [NAME]) == {}
    day = tmp_path / "S1B" / "2019" / "03" / "31" / "EW"
    day.mkdir(parents=True)
    (day / NAME.replace(".SAFE", ".zip")).touch()
    assert len(raw.index_nbs_days(tmp_path, [NAME])) == 1


def test_is_nbs_archive(tmp_path: Path) -> None:
    """A folder with a satellite subfolder is an NBS root; a flat raw folder is not."""
    (tmp_path / "flat").mkdir()
    (tmp_path / "flat" / NAME.replace(".SAFE", ".zip")).write_bytes(b"x")
    (tmp_path / "nbs" / "S1A").mkdir(parents=True)
    assert not raw.is_nbs_archive(tmp_path / "flat")
    assert raw.is_nbs_archive(tmp_path / "nbs")
