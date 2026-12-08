"""Tests for moving images and points with a drift field and for the LIMoSAT matching of task 16."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from icebox_unet.advect import (  # noqa: E402
    advect_points,
    moved_image,
    pixel_to_xy,
    sample_bilinear,
    xy_to_pixel,
)

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trajectories", REPO / "16_trajectories.py")
trajectories = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trajectories)

DAY = 86400.0
PX_PER_DAY = 100 / DAY


def test_moved_image_shifts_by_drift():
    """A feature moves by drift * dt in pixels; u along columns, v down the rows."""
    image = np.zeros((32, 32), "float32")
    image[10, 8] = 1
    drift = np.zeros((2, 32, 32), "float32")
    drift[0], drift[1] = 4 * PX_PER_DAY, 3 * PX_PER_DAY
    moved = moved_image(image, drift, DAY)
    assert np.unravel_index(np.nanargmax(moved), moved.shape) == (13, 12)


def test_advect_points_steps_and_leaving_grid():
    """Each field is one Euler step; a point that leaves the grid becomes NaN."""
    drift = np.zeros((2, 16, 16), "float32")
    drift[0] = 5 * PX_PER_DAY
    steps = advect_points(np.array([4.0, 4.0]), np.array([2.0, 12.0]), [drift] * 2, DAY)
    np.testing.assert_allclose(steps[0][1], [7.0, 17.0], atol=1e-5)
    assert steps[1][1][0] == pytest.approx(12.0, abs=1e-5)
    assert np.isnan(steps[1][1][1])


def test_sample_bilinear_nan_positions():
    """Missing positions give NaN instead of an index error."""
    field = np.arange(16, dtype="float32").reshape(1, 4, 4)
    value = sample_bilinear(field, np.array([1.5, np.nan]), np.array([1.0, 1.0]))
    assert value[0, 0] == pytest.approx(7.0)
    assert np.isnan(value[0, 1])


def test_pixel_xy_round_trip():
    """Pixel centres sit at integer positions."""
    transform = from_origin(1000.0, 5000.0, 100.0, 100.0)
    x, y = pixel_to_xy(transform, np.array([0.0, 2.5]), np.array([0.0, 3.0]))
    np.testing.assert_allclose(x, [1050.0, 1350.0])
    np.testing.assert_allclose(y, [4950.0, 4700.0])
    rows, cols = xy_to_pixel(transform, x, y)
    np.testing.assert_allclose(rows, [0.0, 2.5])
    np.testing.assert_allclose(cols, [0.0, 3.0])


def test_period_file_by_primary_window(tmp_path):
    """The period is chosen by the 1 August boundary."""
    assert (
        trajectories.period_file(tmp_path, pd.Timestamp("2019-07-31")).name
        == "limosat_201805_201907.parquet"
    )
    assert (
        trajectories.period_file(tmp_path, pd.Timestamp("2019-08-01")).name
        == "limosat_201905_202007.parquet"
    )


def _tracks(times, xs, interpolated=None, flags=None):
    n = len(times)
    table = pd.DataFrame(
        {
            "trajectory_id": 1,
            "time": pd.to_datetime(times).astype("datetime64[ns]"),
            "x_m": xs,
            "y_m": 0.0,
            "interpolated": interpolated if interpolated is not None else [False] * n,
            "quality_flags": flags if flags is not None else [0] * n,
        }
    )
    return table.assign(t_obs=table["time"])


def test_positions_linear_between_observations():
    """Position is linear in time between neighbouring observations."""
    tracks = _tracks(["2019-03-01 00:00", "2019-03-01 12:00"], [0.0, 1200.0])
    out = trajectories.positions_at(tracks, np.array([1]), pd.Timestamp("2019-03-01 03:00"))
    assert out["x"].iloc[0] == pytest.approx(300.0)


def test_positions_rejects_gap_flag_and_end():
    """Long gaps, interpolated or flagged displacements and times past the track are invalid."""
    when = pd.Timestamp("2019-03-02 00:00")
    keys = np.array([1])
    gap = _tracks(["2019-03-01 00:00", "2019-03-03 00:00"], [0.0, 1.0])
    assert np.isnan(trajectories.positions_at(gap, keys, when)["x"].iloc[0])
    interpolated = _tracks(
        ["2019-03-01 18:00", "2019-03-02 06:00"], [0.0, 1.0], interpolated=[False, True]
    )
    assert np.isnan(trajectories.positions_at(interpolated, keys, when)["x"].iloc[0])
    flagged = _tracks(["2019-03-01 18:00", "2019-03-02 06:00"], [0.0, 1.0], flags=[0, 2])
    assert np.isnan(trajectories.positions_at(flagged, keys, when)["x"].iloc[0])
    ended = _tracks(["2019-03-01 12:00", "2019-03-01 18:00"], [0.0, 1.0])
    assert np.isnan(trajectories.positions_at(ended, keys, when)["x"].iloc[0])
