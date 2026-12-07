"""Tests for icebox_step1.wind on small synthetic inputs."""

import numpy as np
import pandas as pd
import pytest

from icebox_step1.wind import (
    axis_direction_stats,
    build_index,
    grid_axes,
    rotate_to_3413,
    select_analyses,
)


def _times(start: str, n: int) -> np.ndarray:
    return pd.date_range(start, periods=n, freq="3h").to_numpy()


def test_build_index_merges_and_dedups() -> None:
    """The same analysis in two files counts once; the merged series is regular."""
    index = build_index({"a": _times("2019-04-01", 8), "b": _times("2019-04-01T21:00", 8)})
    assert len(index) == 15
    assert index["file"].iloc[7] == "a"


def test_build_index_rejects_gap() -> None:
    """A missing analysis between files must be detected."""
    with pytest.raises(AssertionError):
        build_index({"a": _times("2019-04-01", 4), "b": _times("2019-04-02", 4)})


def test_select_analyses_nearest_and_end() -> None:
    """Selection starts at the nearest analysis and fails near the end of the data."""
    index = build_index({"a": _times("2019-04-01", 24)})
    chosen = select_analyses(index, pd.Timestamp("2019-04-01 04:10", tz="UTC"))
    assert chosen["time"].iloc[0] == pd.Timestamp("2019-04-01 03:00")
    assert len(chosen) == 8
    with pytest.raises(ValueError):
        select_analyses(index, pd.Timestamp("2019-04-03 12:00"))


def test_rotation_of_known_grid() -> None:
    """A grid rotated by 30 deg maps grid-u=1 to (cos 30, sin 30) and grid-v=1 to 120 deg."""
    ang = np.radians(30)
    cols, rows = np.meshgrid(np.arange(5.0), np.arange(4.0))
    x = cols * np.cos(ang) - rows * np.sin(ang)
    y = cols * np.sin(ang) + rows * np.cos(ang)
    ex, ey = grid_axes(x, y)
    mean, spread = axis_direction_stats(ex)
    assert mean == pytest.approx(30.0) and spread == pytest.approx(0.0, abs=1e-6)
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    wx, wy = rotate_to_3413(ones, zeros, ex, ey)
    assert (wx[0, 0], wy[0, 0]) == pytest.approx((np.cos(ang), np.sin(ang)))
    wx, wy = rotate_to_3413(zeros, ones, ex, ey)
    assert (wx[0, 0], wy[0, 0]) == pytest.approx((-np.sin(ang), np.cos(ang)))
