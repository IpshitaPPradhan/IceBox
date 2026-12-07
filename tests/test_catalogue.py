"""Tests for the scene catalogue helpers."""

import pandas as pd

from icebox_step1 import catalogue as cat


def test_search_window_adds_margin() -> None:
    """The window is the period plus one day on both sides."""
    start, end = cat.search_window("2019-04-01", "2019-05-01")
    assert (start, end) == (pd.Timestamp("2019-03-31"), pd.Timestamp("2019-05-02"))


def test_month_windows_split_at_month_boundaries() -> None:
    """April plus margin is split into March, April and May chunks."""
    windows = cat.month_windows(pd.Timestamp("2019-03-31"), pd.Timestamp("2019-05-02"))
    assert windows == [
        (pd.Timestamp("2019-03-31"), pd.Timestamp("2019-04-01")),
        (pd.Timestamp("2019-04-01"), pd.Timestamp("2019-05-01")),
        (pd.Timestamp("2019-05-01"), pd.Timestamp("2019-05-02")),
    ]


def test_url_uses_catalogue_time_format_and_page_size() -> None:
    """Timestamps carry `.000Z` and $top is at most 1000."""
    url = cat.build_url(
        pd.Timestamp("2019-04-01"), pd.Timestamp("2019-05-01"), [27, 81.6, 46, 83.95]
    )
    assert "ge 2019-04-01T00:00:00.000Z" in url and "lt 2019-05-01T00:00:00.000Z" in url
    assert url.endswith("$top=1000") and "EW_GRDM_1SDH" in url


def _frame(starts: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start": pd.to_datetime(starts, utc=True),
            "name": [f"S1A_{i}" for i in range(len(starts))],
            "satellite": "S1A",
        }
    )


def test_covers_window_rejects_late_start_and_empty_month() -> None:
    """A catalogue starting 28 h after the window start, or with a gap month, is rejected."""
    start, end = pd.Timestamp("2019-03-31"), pd.Timestamp("2019-05-02")
    assert not cat.covers_window(_frame(["2019-04-01T04:00", "2019-05-01T20:00"]), start, end)[0]
    assert not cat.covers_window(_frame(["2019-03-31T04:00", "2019-05-01T20:00"]), start, end)[0]
    ok = _frame(["2019-03-31T04:00", "2019-04-15T00:00", "2019-05-01T20:00"])
    assert cat.covers_window(ok, start, end)[0]


def test_select_window_drops_cog_and_outside() -> None:
    """COG copies and scenes outside the window are removed."""
    frame = _frame(["2019-03-30T23:00", "2019-04-01T00:00", "2019-04-02T00:00"])
    frame.loc[2, "name"] = "S1A_COG_x"
    out = cat.select_window(frame, pd.Timestamp("2019-03-31"), pd.Timestamp("2019-05-02"))
    assert out["name"].tolist() == ["S1A_1"]
