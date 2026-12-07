"""Tests for scene-name parsing and triplet validation."""

import pandas as pd
import pytest

from icebox_step1 import triplets as trp

NAME = "S1A_EW_GRDM_1SDH_20190401T050857_20190401T051001_026592_02FB55_64B6.SAFE"


def test_scene_key_and_datatake() -> None:
    """The scene key drops the copy code; the datatake is the 8th part."""
    assert trp.scene_key(NAME) == NAME.removesuffix("_64B6.SAFE")
    assert trp.scene_key(NAME) == trp.scene_key(NAME.replace("64B6", "AAAA"))
    assert trp.datatake_id(NAME) == "02FB55"


def test_split_name_rejects_bad_names() -> None:
    """Names without 9 parts are rejected."""
    with pytest.raises(AssertionError):
        trp.split_name("S1A_EW_GRDM.SAFE")


def _toy() -> tuple[pd.Series, pd.DataFrame, set[str], tuple[pd.Timestamp, pd.Timestamp]]:
    names = [
        NAME.replace("20190401", f"2019040{d}").replace("026592", f"02659{d}") for d in (1, 2, 3)
    ]
    starts = pd.to_datetime(["2019-04-01 05:00", "2019-04-02 05:00", "2019-04-03 05:30"], utc=True)
    passes = pd.DataFrame(
        {
            "satellite": "S1A",
            "datatake": "X",
            "start": starts,
            "end": starts,
            "n_slices": 1,
            "pass_km2": 1,
            "names": names,
        }
    )
    row = pd.Series(
        {
            "t_minus_24": starts[0],
            "t": starts[1],
            "t_plus_24": starts[2],
            "satellites": "S1A-S1A-S1A",
            "overlap_km2": 20000,
            "n_slices": 3,
            "names": ";".join(names),
        }
    )
    keys = {trp.scene_key(n) for n in names}
    period = (pd.Timestamp("2019-04-01", tz="UTC"), pd.Timestamp("2019-05-01", tz="UTC"))
    return row, passes, keys, period


def test_validate_triplet_accepts_good_and_flags_bad() -> None:
    """A consistent toy triplet passes; wrong gap, small overlap and unknown scene are flagged."""
    row, passes, keys, period = _toy()
    problems, found = trp.validate_triplet(row, passes, keys, period)
    assert problems == [] and len(found) == 3
    small = row.copy()
    small["overlap_km2"] = 100
    problems, _ = trp.validate_triplet(small, passes, set(), period)
    assert any("overlap" in p for p in problems) and any("catalogue" in p for p in problems)
    late_passes = passes.copy()
    shifted = passes["start"].iloc[2] + pd.Timedelta(hours=2)
    late_passes["start"] = [*passes["start"].iloc[:2], shifted]
    late = row.copy()
    late["t_plus_24"] = shifted
    problems, _ = trp.validate_triplet(late, late_passes, keys, period)
    assert any("gap" in p for p in problems)
