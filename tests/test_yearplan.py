"""Tests for the year configurations and bookkeeping."""

from pathlib import Path

import pandas as pd

from icebox_step1 import yearplan as yp

TEMPLATE = {
    "run_name": "2019-04",
    "period_start": "2019-04-01",
    "period_end": "2019-05-01",
    "exclude_t_from": "2019-04-30",
    "raw_dirs": ["/raw", "/nbs"],
    "output_root": "/runs",
    "grid_step": 25,
}
SLICE = "S1B_EW_GRDM_1SDH_2019{md}T051532_2019{md}T051636_015594_01D3B9_E6A5.SAFE"


def test_month_period_wraps_year() -> None:
    """December ends on 1 January of the next year; February has no 29th in 2019."""
    assert yp.month_period(2019, 12) == ("2019-12-01", "2020-01-01")
    assert yp.month_period(2019, 2) == ("2019-02-01", "2019-03-01")


def test_year_configs_share_passes_and_drop_april_cutoff() -> None:
    """All runs share one pass folder; only December (and the year) get the 31 Dec cutoff."""
    configs = yp.year_configs(TEMPLATE, 2019, ["/nbs"], next_year_wind=False)
    assert list(configs)[:2] == ["2019", "2019-01"] and len(configs) == 13
    assert {c["passes_dir"] for c in configs.values()} == {"/runs/2019/04_passes"}
    shared = yp.year_configs(TEMPLATE | {"precomputed_passes_dir": "/passes"}, 2019, ["/nbs"], True)
    assert {c["passes_dir"] for c in shared.values()} == {"/passes"}
    assert {c["raw_dirs"][0] for c in configs.values()} == {"/nbs"}
    assert configs["2019"]["period_end"] == "2020-01-01"
    assert configs["2019-12"]["exclude_t_from"] == "2019-12-31"
    assert configs["2019"]["exclude_t_from"] == "2019-12-31"
    assert "exclude_t_from" not in configs["2019-04"]
    assert configs["2019-07"]["grid_step"] == 25
    with_wind = yp.year_configs(TEMPLATE, 2019, ["/nbs"], next_year_wind=True)
    assert all("exclude_t_from" not in c for c in with_wind.values())


def test_carra2_has_day(tmp_path: Path) -> None:
    """A 5-day file covering the day is found; other periods are not."""
    (tmp_path / "carra2_2019-12-26_31.grib").touch()
    assert not yp.carra2_has_day(tmp_path, "2020-01-01")
    (tmp_path / "carra2_2020-01-01_05.grib").touch()
    assert yp.carra2_has_day(tmp_path, "2020-01-01")


def test_slice_coverage_per_month() -> None:
    """Slices are counted once per month and a triplet needs all of its slices."""
    a, b, c = (SLICE.format(md=md) for md in ("0131", "0201", "0202"))
    triplets = pd.DataFrame(
        {
            "t": pd.to_datetime(["2019-01-31 05:15", "2019-02-01 05:15"], utc=True),
            "names": [f"{a};{b}", f"{b};{c}"],
        }
    )
    manifest = pd.DataFrame(
        {"slice_name": [a, b, c], "found_path": ["/nbs/x", "/nbs/y", ""], "source": ["/nbs"] * 3}
    )
    table = yp.slice_coverage(triplets, manifest).set_index("month")
    assert table.loc["2019-01", "slices_found"] == 2
    assert table.loc["2019-02", "slices_missing"] == 1
    assert table.loc["2019-02", "triplets_all_slices"] == 0
    assert table.loc["2019-01", "found_in_nbs"] == 2


def test_storage_estimate_totals() -> None:
    """Stacks and chips scale with triplets; passes appear as a separate row."""
    table = yp.storage_estimate(
        pd.Series([10, 20], index=["2019-01", "2019-02"]), 100,
        stack_gb=1.0, chips_per_triplet=5, chip_mb=40.0, pass_gb=0.2,
    )
    assert table["stacks_GB"].tolist() == [10.0, 20.0, 0.0]
    assert table.loc[0, "chips_GB"] == 2.0
    assert table.loc[2, "total_GB"] == 20.0


def test_folder_size(tmp_path: Path) -> None:
    """Sizes add up over subfolders; a missing folder has size 0."""
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f").write_bytes(b"x" * 1000)
    (tmp_path / "g").write_bytes(b"x" * 500)
    assert yp.folder_size_gb(tmp_path) == 1500 / 1e9
    assert yp.folder_size_gb(tmp_path / "nope") == 0.0
