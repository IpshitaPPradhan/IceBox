"""Chip placement (task 07)."""

import numpy as np

CHIP_PX = 1024
CHIP_STEP_PX = 128
MIN_VECTORS = 400
INPUT_BANDS = (
    "sar_hh_gamma0",
    "sar_hv_gamma0",
    "incidence_angle_deg",
    "past_drift_u_m_s",
    "past_drift_v_m_s",
    "future_wind_u_m_s",
    "future_wind_v_m_s",
)
TARGET_BANDS = ("future_drift_u_m_s", "future_drift_v_m_s")


def place_chips(
    valid: np.ndarray, chip_px: int = CHIP_PX, step_px: int = CHIP_STEP_PX
) -> list[tuple[int, int]]:
    """Greedy, non-overlapping placement of fully valid squares, row by row.

    Scanning is row by row with a `step_px` step; a square is taken when it is fully valid and
    does not overlap an earlier one.

    Returns:
        List of (row, col) of the top-left corners.
    """
    assert valid.ndim == 2, f"valid must be 2D, got {valid.ndim}D"
    height, width = valid.shape
    integral = np.zeros((height + 1, width + 1), np.int64)
    integral[1:, 1:] = valid.cumsum(axis=0).cumsum(axis=1)
    taken = np.zeros(valid.shape, bool)
    corners = []
    for row in range(0, height - chip_px + 1, step_px):
        for col in range(0, width - chip_px + 1, step_px):
            count = (
                integral[row + chip_px, col + chip_px]
                - integral[row, col + chip_px]
                - integral[row + chip_px, col]
                + integral[row, col]
            )
            if (
                count == chip_px * chip_px
                and not taken[row : row + chip_px, col : col + chip_px].any()
            ):
                taken[row : row + chip_px, col : col + chip_px] = True
                corners.append((row, col))
    return corners


def vectors_in_chip(
    pm_rows: np.ndarray,
    pm_cols: np.ndarray,
    keep: np.ndarray,
    row: int,
    col: int,
    chip_px: int = CHIP_PX,
) -> int:
    """Count the good pattern-matching vectors whose position lies inside a chip.

    Returns:
        Number of good vectors inside the chip.
    """
    assert pm_rows.shape == pm_cols.shape == keep.shape, "PM arrays must have the same shape"
    inside = (pm_rows >= row) & (pm_rows < row + chip_px)
    inside &= (pm_cols >= col) & (pm_cols < col + chip_px)
    return int((keep & inside).sum())


def reject_reasons(
    n_past: int, n_future: int, ice_fraction: float, min_vectors: int = MIN_VECTORS
) -> list[str]:
 
    reasons = []
    if n_past < min_vectors:
        reasons.append(f"past vectors {n_past} < {min_vectors}")
    if n_future < min_vectors:
        reasons.append(f"future vectors {n_future} < {min_vectors}")
    if ice_fraction < 1.0:
        reasons.append(f"ice chart OK on only {ice_fraction:.0%}")
    return reasons
