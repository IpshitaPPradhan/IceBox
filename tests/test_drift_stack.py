"""Tests for drift, icechart, wind interpolation and stack helpers on synthetic inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio import Affine

from icebox_step1 import drift, icechart, stack, wind


def test_velocity_conversion_and_sign() -> None:
    """1 pixel in 1000 s is 0.1 m/s; a backward pair is flipped to a forward velocity."""
    du, dv = np.array([1.0]), np.array([-2.0])
    assert drift.displacement_to_velocity(du, dv, 1000.0) == pytest.approx((0.1, -0.2))
    u, v = drift.displacement_to_velocity(du, dv, 1000.0, forward=False)
    assert (u[0], v[0]) == pytest.approx((-0.1, 0.2))
    with pytest.raises(AssertionError):
        drift.displacement_to_velocity(du, dv, 0.0)


def test_good_vectors_threshold_and_nan() -> None:
    """r*h must exceed 4; NaN is bad."""
    r, h = np.array([0.5, 0.5, np.nan]), np.array([9.0, 7.0, 9.0])
    assert drift.good_vectors(r, h).tolist() == [True, False, False]


def test_rogue_filter_removes_outlier() -> None:
    """A vector far off a uniform field is dropped, the others are kept."""
    u, v = np.full((7, 7), 5.0), np.full((7, 7), 2.0)
    u[3, 3] = 60.0
    keep = drift.rogue_filter(u, v, np.ones((7, 7), bool))
    assert not keep[3, 3] and keep[0:2, 0:2].all()


def test_template_centre_fix_is_centred() -> None:
    """With the fix, an odd-sized template cut at (r, c) has the pixel (r, c) in its centre."""
    img = np.zeros((50, 50), np.uint8)
    img[20, 30] = 255
    template = drift.get_template_centred(img, 30, 20, 0, 5)
    assert np.unravel_index(np.argmax(template), template.shape) == (2, 2)


def test_distance_to_vectors() -> None:
    """Distance to a single vector at 3 pixels is 0.3 km at 100 m pixels."""
    keep = np.array([[True]])
    dist = drift.dist_to_vectors_km(np.array([[0.0]]), np.array([[0.0]]), keep, (4, 4))
    assert dist[0, 3] == pytest.approx(0.3) and dist[0, 0] == 0.0


def test_sic_rule_excludes_land_and_low_classes() -> None:
    """Land (157), 0, 5 and 25 are not ice; 55..100 are."""
    values = np.array([0, 5, 25, 55, 80, 95, 100, 157])
    assert icechart.sic_ok(values).tolist() == [False, False, False, True, True, True, True, False]


def test_nearest_chart_to_midnight() -> None:
    """The chart nearest to the date's midnight is chosen, not the nearest to the image time."""
    charts = pd.to_datetime(["2019-04-01T15:00", "2019-04-03T15:00"]).to_numpy()
    chosen = icechart.nearest_chart_times(charts, [pd.Timestamp("2019-04-02 10:00", tz="UTC")])
    assert chosen[0] == pd.Timestamp("2019-04-01T15:00")


def test_chart_ok_mask_requires_all_dates() -> None:
    """A pixel is ok only if SIC > 25 in every chart; points outside the 5 km radius are not ok."""
    xs, ys = np.meshgrid(np.arange(0.0, 10_000.0, 1000.0), np.arange(0.0, 10_000.0, 1000.0))
    ice, other = np.full(xs.shape, 80), np.full(xs.shape, 80)
    other[:, 5:] = 157
    transform = Affine(100.0, 0, 0.0, 0, -100.0, 10_000.0)
    both = icechart.chart_ok_mask([ice, other], xs, ys, transform, (100, 100))
    assert both[50, 10] == 1.0 and both[50, 90] == 0.0
    far = icechart.chart_ok_mask([ice], xs + 50_000, ys, transform, (100, 100))
    assert far.sum() == 0


def test_wind_interpolation_axes() -> None:
    """A uniform +x wind gives u > 0, v = 0; a +y wind gives negative v (rows down)."""
    xs, ys = np.meshgrid(np.arange(-2000.0, 12_000.0, 500.0), np.arange(-2000.0, 12_000.0, 500.0))
    transform = Affine(100.0, 0, 0.0, 0, -100.0, 10_000.0)
    u, v = wind.interpolate_to_stack(
        xs, ys, np.full(xs.shape, 3.0), np.full(xs.shape, 4.0), transform, (60, 80)
    )
    assert u.shape == (60, 80) and u == pytest.approx(3.0) and v == pytest.approx(-4.0)
    # Stack corner outside the CARRA2 hull is filled from the nearest point.
    u2, _ = wind.interpolate_to_stack(
        xs[:, :20],
        ys[:, :20],
        np.full(xs[:, :20].shape, 3.0),
        np.full(xs[:, :20].shape, 4.0),
        transform,
        (60, 80),
    )
    assert u2 == pytest.approx(3.0)
    with pytest.raises(ValueError):
        wind.interpolate_to_stack(
            xs + 400_000, ys, np.ones(xs.shape), np.ones(xs.shape), transform, (60, 80)
        )


def _write_pass(path: Path, left: float, top: float, shape: tuple[int, int]) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=shape[1],
        height=shape[0],
        count=3,
        dtype="float32",
        crs="EPSG:3413",
        transform=Affine(100.0, 0, left, 0, -100.0, top),
    ) as dst:
        dst.write(np.ones((3, *shape), "float32"))


def test_common_windows_exact(tmp_path: Path) -> None:
    """Windows of two shifted passes select the same ground rectangle."""
    _write_pass(tmp_path / "a.tif", 0.0, 10_000.0, (100, 100))
    _write_pass(tmp_path / "b.tif", 3000.0, 8000.0, (100, 100))
    with rasterio.open(tmp_path / "a.tif") as a, rasterio.open(tmp_path / "b.tif") as b:
        windows, transform = stack.common_windows({"a": a, "b": b})
    assert (windows["a"].col_off, windows["a"].row_off) == (30, 20)
    assert (windows["b"].col_off, windows["b"].row_off) == (0, 0)
    assert (
        (windows["a"].width, windows["a"].height)
        == (windows["b"].width, windows["b"].height)
        == (70, 80)
    )
    assert transform.c == 3000.0 and transform.f == 8000.0


def test_valid_requires_all_images() -> None:
    """Zero in any band of any image invalidates the pixel."""
    good = np.ones((3, 2, 2), "float32")
    bad = good.copy()
    bad[1, 0, 0] = 0
    assert stack.valid_in_all([good, bad]).tolist() == [[False, True], [True, True]]


def test_files_for_period_skips_other_months() -> None:
    """Only the April files are used for an April run; unknown names fail loudly."""
    names = [
        "carra2_2018-12-21_25.grib",
        "carra2_2019-03-26_31.grib",
        "carra2_2019-04-01_05.grib",
        "carra2_2019-04-26_30.grib",
        "carra2_2019-05-11_15.grib",
    ]
    kept = wind.files_for_period([Path(n) for n in names], "2019-04-01", "2019-05-01")
    assert [p.name for p in kept] == names[1:4]
    with pytest.raises(AssertionError):
        wind.files_for_period([Path("other.grib")], "2019-04-01", "2019-05-01")
