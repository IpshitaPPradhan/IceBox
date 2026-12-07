"""CARRA2 10 m wind: analysis index, 8-analysis future mean, rotation to EPSG:3413 axes."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio import Affine
from scipy import ndimage as nd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

WIND_STEPS = 8
ANALYSIS_DT_H = 3
GRID_AXIS_SPREAD_MAX_DEG = 0.5  # the grid x axis must point the same way everywhere
ORIENTATION_TOL_DEG = 0.1
ORIENTATION_OFFSET_DEG = 45.0  # grid x axis angle on EPSG:3413 = GRIB orientation + 45 deg (pilot)
UV_RELATIVE_TO_GRID_FLAG = 8  # GRIB2 resolutionAndComponentFlags: bit 5 (u, v relative to the grid)
MAX_FILL_DISTANCE_M = 300_000.0  # farthest stack point filled from the nearest CARRA2 point
INTERP_STEP_PX = 5  # wind is evaluated every 5th pixel (500 m) and upsampled
GRIB_NAME_PATTERN = re.compile(r"carra2_(\d{4}-\d{2})-(\d{2})_(\d{2})\.grib$")
MAX_PLAUSIBLE_WIND_M_S = 60.0  # sanity limit for a 24 h mean 10 m wind


def wrap_deg(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angles in degrees to [-180, 180).
    """
    return (angle + 180.0) % 360.0 - 180.0


def build_index(file_times: dict[str, np.ndarray], step_h: int = ANALYSIS_DT_H) -> pd.DataFrame:
    rows = sorted(
        (pd.Timestamp(t), name, i)
        for name, times in file_times.items()
        for i, t in enumerate(times)
    )
    index = pd.DataFrame(rows, columns=["time", "file", "position"])
    index = index.drop_duplicates("time").reset_index(drop=True)
    gaps = index["time"].diff().dropna().unique()
    assert len(index) > 0, "no CARRA2 analyses found"
    assert all(g == pd.Timedelta(hours=step_h) for g in gaps), (
        f"CARRA2 analyses are not {step_h} h apart: gaps {sorted(gaps)}"
    )
    return index


def select_analyses(index: pd.DataFrame, t: pd.Timestamp, steps: int = WIND_STEPS) -> pd.DataFrame:
    t = t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t
    nearest = int(np.argmin(np.abs((index["time"] - t).dt.total_seconds().to_numpy())))
    chosen = index.iloc[nearest : nearest + steps]
    if len(chosen) < steps:
        raise ValueError(
            f"CARRA2 lacks {steps} analyses from {index['time'].iloc[nearest]} "
            f"(index ends {index['time'].iloc[-1]})"
        )
    return chosen


def grid_axes(
    x: np.ndarray, y: np.ndarray, i_scans_negatively: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors of the CARRA2 grid axes expressed in EPSG:3413 (x, y) components.

    Args:
        x: EPSG:3413 x of every grid point, shape (ny, nx).
        y: EPSG:3413 y of every grid point, shape (ny, nx).
        i_scans_negatively: GRIB flag; if True the file's i direction is reversed.

    Returns:
        (ex, ey), each of shape (2, ny, nx): the grid's x and y axis directions.
    """
    ex = np.stack([np.gradient(x, axis=1), np.gradient(y, axis=1)])
    ex /= np.hypot(ex[0], ex[1])
    if i_scans_negatively:
        ex = -ex
    ey = np.stack([-ex[1], ex[0]])
    return ex, ey


def rotate_to_3413(
    u_grid: np.ndarray, v_grid: np.ndarray, ex: np.ndarray, ey: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grid-relative wind components into EPSG:3413 x/y components.

    Args:
        u_grid: Component along the CARRA2 grid x axis.
        v_grid: Component along the CARRA2 grid y axis.
        ex: Grid x axis direction in EPSG:3413 (from `grid_axes`).
        ey: Grid y axis direction in EPSG:3413 (from `grid_axes`).

    Returns:
        (wx, wy): components along +x and +y of EPSG:3413 (y up).
    """
    return (u_grid * ex[0] + v_grid * ey[0], u_grid * ex[1] + v_grid * ey[1])


def axis_direction_stats(ex: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Mean direction of the grid x axis on EPSG:3413 and its largest deviation.

    Args:
        ex: Grid x axis direction, shape (2, ny, nx).
        mask: Optional boolean (ny, nx) selection of points to use.

    Returns:
        (mean_deg, max_deviation_deg); the deviation is ~0 on a polar-stereographic grid.
    """
    ex_x, ex_y = (ex[0], ex[1]) if mask is None else (ex[0][mask], ex[1][mask])
    alpha = np.angle(ex_x + 1j * ex_y)
    mean = np.angle(np.mean(np.exp(1j * alpha)))
    spread = np.max(np.abs(np.angle(np.exp(1j * (alpha - mean)))))
    return float(np.degrees(mean)), float(np.degrees(spread))


def implied_orientation_deg(mean_axis_deg: float) -> float:
    """GRIB `orientationOfTheGridInDegrees` implied by the grid x axis direction on EPSG:3413.

    Args:
        mean_axis_deg: Mean direction of the grid x axis on EPSG:3413 (degrees).

    Returns:
        Orientation angle in degrees, wrapped to [-180, 180).
    """
    return float(wrap_deg(mean_axis_deg - ORIENTATION_OFFSET_DEG))


def interpolate_to_stack(
    x: np.ndarray,
    y: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    transform: Affine,
    shape: tuple[int, int],
    pixel_m: float = 100.0,
    step: int = INTERP_STEP_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the wind (EPSG:3413 x/y components) to the stack grid in image convention.
    """
    height, width = shape
    rows = np.minimum(np.arange(int(np.ceil(height / step))) * step + step // 2, height - 1)
    cols = np.minimum(np.arange(int(np.ceil(width / step))) * step + step // 2, width - 1)
    gx, gy = np.meshgrid(transform.c + (cols + 0.5) * pixel_m, transform.f - (rows + 0.5) * pixel_m)
    interp = LinearNDInterpolator(np.c_[x.ravel(), y.ravel()], np.c_[wx.ravel(), wy.ravel()])
    values = interp(gx, gy)
    missing = ~np.isfinite(values[..., 0])
    if missing.any():
        # Stack rectangle can exceed the cropped CARRA2 window (invalid corners): nearest fill.
        points = np.c_[x.ravel(), y.ravel()]
        dist, idx = cKDTree(points).query(np.c_[gx[missing], gy[missing]])
        if dist.max() > MAX_FILL_DISTANCE_M:
            raise ValueError(f"stack is {dist.max() / 1000:.0f} km away from the CARRA2 points")
        values[missing] = np.c_[wx.ravel(), wy.ravel()][idx]
    up_x = nd.zoom(values[..., 0], step, order=1, mode="nearest")[:height, :width]
    up_y = nd.zoom(values[..., 1], step, order=1, mode="nearest")[:height, :width]
    return up_x.astype("float32"), (-up_y).astype("float32")


def files_for_period(files: list[Path], start: str, end: str, margin_days: int = 2) -> list[Path]:
    """Keep the CARRA2 files `carra2_<YYYY-MM>-<D1>_<D2>.grib` that overlap the run period.
    """
    first = pd.Timestamp(start) - pd.Timedelta(days=margin_days)
    last = pd.Timestamp(end) + pd.Timedelta(days=margin_days)
    kept = []
    for path in files:
        match = GRIB_NAME_PATTERN.search(path.name)
        assert match, f"unexpected CARRA2 file name {path.name}"
        file_first = pd.Timestamp(f"{match.group(1)}-{match.group(2)}")
        file_last = pd.Timestamp(f"{match.group(1)}-{match.group(3)}") + pd.Timedelta(days=1)
        if file_first <= last and file_last >= first:
            kept.append(path)
    return kept
