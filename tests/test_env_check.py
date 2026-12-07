"""Tests for the environment check helpers."""

from pathlib import Path

from icebox_step1 import env_check as ec
from icebox_step1.config import (
    load_config,
    pass_search_dirs,
    resolve_path,
    scratch_dir,
)


def test_readable_dir_reports_missing(tmp_path: Path) -> None:
    """A missing folder fails, an existing one counts its entries."""
    assert not ec.check_readable_dir("x", tmp_path / "nope").ok
    (tmp_path / "a").touch()
    check = ec.check_readable_dir("x", tmp_path)
    assert check.ok and "1 top-level" in check.detail


def test_output_fails_when_margin_too_large(tmp_path: Path) -> None:
    """Free-space check fails if the requested margin exceeds the disk."""
    checks = ec.check_output(tmp_path / "run", keep_free_gb=1e9)
    assert checks[0].ok and not checks[1].ok
    assert not (tmp_path / "run" / ".write_probe.part").exists()


def test_carra2_needs_files_for_the_period(tmp_path: Path) -> None:
    """Only CARRA2 files overlapping the run period count."""
    assert not ec.check_carra2(tmp_path, "2019-04-01", "2019-05-01").ok
    (tmp_path / "carra2_2019-02-01_05.grib").touch()
    assert not ec.check_carra2(tmp_path, "2019-04-01", "2019-05-01").ok
    (tmp_path / "carra2_2019-04-01_05.grib").touch()
    check = ec.check_carra2(tmp_path, "2019-04-01", "2019-05-01")
    assert check.ok and "1 of 2 files" in check.detail


def test_load_config_requires_keys(tmp_path: Path) -> None:
    """A config without the essential keys is rejected."""
    bad = tmp_path / "c.json"
    bad.write_text("{}", encoding="utf-8")
    try:
        load_config(bad)
    except AssertionError:
        return
    raise AssertionError("expected failure")


def test_resolve_path_relative(tmp_path: Path) -> None:
    """Relative paths resolve against the given base."""
    assert resolve_path("../x", tmp_path / "a") == (tmp_path / "x").resolve()


def test_count_missing_passes(tmp_path) -> None:
    """Only passes whose TIFF is in no folder count as missing."""
    name_a = "S1A_EW_GRDM_1SDH_20190401T050857_20190401T050957_000001_02FB55_AAAA.SAFE"
    name_b = "S1B_EW_GRDM_1SDH_20190402T050857_20190402T050957_000002_01D3B9_BBBB.SAFE"
    table = tmp_path / "passes.csv"
    table.write_text(f"names\n{name_a}\n{name_b}\n", encoding="utf-8")
    ready = tmp_path / "ready"
    ready.mkdir()
    assert ec.count_missing_passes(table, [ready]) == 2
    (ready / "S1A_20190401T050857_02FB55_g0_3413.tif").write_bytes(b"x")
    assert ec.count_missing_passes(table, [ready]) == 1


def test_passes_dir_and_scratch_override(tmp_path, monkeypatch) -> None:
    """A shared pass folder comes first in the search; ICEBOX_TMP overrides the scratch folder."""
    config = {"output_root": str(tmp_path), "run_name": "2019-01",
              "precomputed_passes_dir": str(tmp_path / "ready")}
    assert pass_search_dirs(config) == [tmp_path / "2019-01" / "04_passes", tmp_path / "ready"]
    config["passes_dir"] = str(tmp_path / "2019" / "04_passes")
    assert pass_search_dirs(config)[0] == tmp_path / "2019" / "04_passes"
    config["passes_dir"] = str(tmp_path / "ready")
    assert pass_search_dirs(config) == [tmp_path / "ready"]
    monkeypatch.delenv("ICEBOX_TMP", raising=False)
    assert scratch_dir(config, tmp_path / "out") == tmp_path / "out" / "tmp"
    monkeypatch.setenv("ICEBOX_TMP", str(tmp_path / "job7"))
    assert scratch_dir(config, tmp_path / "out") == tmp_path / "job7"
