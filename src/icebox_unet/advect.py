"""Moving images and points with a drift field on the chip grid (u = columns, v = rows down)."""

import numpy as np
import torch
import torch.nn.functional as F
from rasterio import Affine

PIXEL_M = 100.0


def moved_image(image: np.ndarray, drift: np.ndarray, dt_s: float) -> np.ndarray:
    """Image moved by a drift field: each pixel takes the value from where it came from.

    Pixels whose source lies outside the image or on missing data become NaN.
    """
    height, width = image.shape
    rows, cols = np.mgrid[0:height, 0:width].astype("float32")
    src_c = cols - np.nan_to_num(drift[0]) * dt_s / PIXEL_M
    src_r = rows - np.nan_to_num(drift[1]) * dt_s / PIXEL_M
    grid = np.stack([2 * src_c / (width - 1) - 1, 2 * src_r / (height - 1) - 1], axis=-1)[None]
    valid = np.isfinite(image).astype("float32")
    stacked = torch.from_numpy(np.stack([np.nan_to_num(image), valid]).astype("float32")[None])
    out = F.grid_sample(
        stacked, torch.from_numpy(grid.astype("float32")), mode="bilinear", align_corners=True
    )[0].numpy()
    return np.where(out[1] > 0.99, out[0] / np.maximum(out[1], 1e-6), np.nan).astype("float32")


def sample_bilinear(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Field values at fractional pixel positions; NaN outside the grid."""
    _, height, width = field.shape
    inside = (rows >= 0) & (rows <= height - 1) & (cols >= 0) & (cols <= width - 1)
    r = np.clip(np.nan_to_num(rows), 0, height - 1.000001)
    c = np.clip(np.nan_to_num(cols), 0, width - 1.000001)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    value = (
        field[:, r0, c0] * (1 - fr) * (1 - fc)
        + field[:, r0 + 1, c0] * fr * (1 - fc)
        + field[:, r0, c0 + 1] * (1 - fr) * fc
        + field[:, r0 + 1, c0 + 1] * fr * fc
    )
    return np.where(inside, value, np.nan)


def advect_points(
    rows: np.ndarray, cols: np.ndarray, drifts: list[np.ndarray], dt_s: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Positions after each step of a sequence of drift fields, one Euler step per field."""
    out = []
    for drift in drifts:
        u, v = sample_bilinear(drift, rows, cols)
        rows, cols = rows + v * dt_s / PIXEL_M, cols + u * dt_s / PIXEL_M
        out.append((rows, cols))
    return out


def xy_to_pixel(transform: Affine, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:3413 coordinates to fractional (row, col) with pixel centres at integers."""
    cols, rows = ~transform * (np.asarray(x), np.asarray(y))
    return np.asarray(rows) - 0.5, np.asarray(cols) - 0.5


def pixel_to_xy(
    transform: Affine, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fractional (row, col) with pixel centres at integers to EPSG:3413 coordinates."""
    x, y = transform * (np.asarray(cols) + 0.5, np.asarray(rows) + 0.5)
    return np.asarray(x), np.asarray(y)
