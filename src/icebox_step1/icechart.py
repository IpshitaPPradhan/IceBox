"""Ice chart rule: sea ice concentration class per pixel at the three dates of a triplet."""

import numpy as np
import pandas as pd
from rasterio import Affine
from scipy.spatial import cKDTree

SIC_MIN = 25  # a pixel is sea ice if SIC > 25
SIC_MAX = 100  # larger codes (157 = land) are not concentrations
EVAL_STEP_PX = 10  # the rule is evaluated every 10th pixel (1 km) and repeated
MAX_CHART_DIST_M = 5000.0  # nearest chart point must be closer than this
MARGIN_M = 20_000.0


def sic_ok(values: np.ndarray, sic_min: float = SIC_MIN, sic_max: float = SIC_MAX) -> np.ndarray:
    """Return True where the chart value is a concentration class above `sic_min`.

    Args:
        values: Chart values (classes 0, 5, 25, 55, 80, 95, 100; 157 = land).
        sic_min: Exclusive lower limit.
        sic_max: Inclusive upper limit (excludes the land code).

    Returns:
        Boolean array.
    """
    return (values > sic_min) & (values <= sic_max)


def nearest_chart_times(
    chart_times: np.ndarray, image_times: list[pd.Timestamp]
) -> list[pd.Timestamp]:
    """Pick, for each image time, the chart nearest to that date's midnight.

    Args:
        chart_times: Available chart times (datetime64).
        image_times: Image acquisition times (tz-aware or naive UTC).

    Returns:
        The chosen chart times, one per image.
    """
    charts = pd.DatetimeIndex(chart_times)
    chosen = []
    for time in image_times:
        midnight = (time.tz_convert("UTC").tz_localize(None) if time.tzinfo else time).normalize()
        chosen.append(charts[int(np.argmin(np.abs((charts - midnight).total_seconds())))])
    return chosen


def chart_ok_mask(
    fields: list[np.ndarray],
    chart_x: np.ndarray,
    chart_y: np.ndarray,
    transform: Affine,
    shape: tuple[int, int],
    pixel_m: float = 100.0,
    step: int = EVAL_STEP_PX,
) -> np.ndarray:
    """Per-pixel mask: ice (SIC > 25) in ALL charts. Land, open water and no-chart pixels are False.

    Args:
        fields: Chart arrays on the chart grid (one per date).
        chart_x: EPSG:3413 x of the chart grid points.
        chart_y: EPSG:3413 y of the chart grid points.
        transform: Affine transform of the stack (north-up, `pixel_m` pixels).
        shape: Stack shape (rows, columns).
        pixel_m: Pixel size in metres.
        step: Evaluation step in pixels; the result is repeated to full resolution.

    Returns:
        float32 mask of shape `shape` (1.0 = ok).
    """
    height, width = shape
    x0, x1 = transform.c, transform.c + width * pixel_m
    y1, y0 = transform.f, transform.f - height * pixel_m
    near = (
        (chart_x > x0 - MARGIN_M)
        & (chart_x < x1 + MARGIN_M)
        & (chart_y > y0 - MARGIN_M)
        & (chart_y < y1 + MARGIN_M)
    )
    rows = np.minimum(np.arange(int(np.ceil(height / step))) * step + step // 2, height - 1)
    cols = np.minimum(np.arange(int(np.ceil(width / step))) * step + step // 2, width - 1)
    gx, gy = np.meshgrid(x0 + (cols + 0.5) * pixel_m, y1 - (rows + 0.5) * pixel_m)
    ok = np.zeros(gx.shape, bool)
    if near.any():
        dist, idx = cKDTree(np.c_[chart_x[near], chart_y[near]]).query(
            np.c_[gx.ravel(), gy.ravel()], distance_upper_bound=MAX_CHART_DIST_M
        )
        found = np.isfinite(dist)
        ok = found.reshape(gx.shape).copy()
        for field in fields:
            values = np.zeros(gx.size)
            values[found] = field[near][idx[found]]
            ok &= sic_ok(values).reshape(gx.shape)
    full = np.repeat(np.repeat(ok, step, 0), step, 1)[:height, :width]
    return full.astype("float32")
