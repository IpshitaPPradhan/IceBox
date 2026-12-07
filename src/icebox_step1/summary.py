"""Statistics for the task 08 sanity checks (wind versus drift, wind source comparison)."""

import numpy as np

KM_PER_DAY_PER_M_S = 86.4


def wrap_deg(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angles to [-180, 180).
    """
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def direction_deg(x: float, y: float) -> float:
    """Direction of a vector in the EPSG:3413 plane (counter-clockwise from +x, y up).
    """
    return float(np.degrees(np.arctan2(y, x)))


def turning_right_deg(wind_xy: tuple[float, float], drift_xy: tuple[float, float]) -> float:
    """Angle by which the drift is turned to the right (clockwise) of the wind.
    """
    return float(wrap_deg(direction_deg(*wind_xy) - direction_deg(*drift_xy)))


def wind_drift_stats(
    wind_u: np.ndarray, wind_v: np.ndarray, drift_u: np.ndarray, drift_v: np.ndarray
) -> dict[str, float]:
    """Chip-mean wind-drift check from image-convention components (u = columns, v = rows down).

    Args:
        wind_u: Wind along image columns (m/s).
        wind_v: Wind along image rows (m/s, downwards).
        drift_u: Drift along image columns (m/s).
        drift_v: Drift along image rows (m/s, downwards).

    Returns:
        Mean wind speed (m/s), mean drift speed (m/s), drift/wind ratio (%) and the angle the
        drift is turned right of the wind (degrees).
    """
    wind_xy = (float(np.mean(wind_u)), -float(np.mean(wind_v)))
    drift_xy = (float(np.mean(drift_u)), -float(np.mean(drift_v)))
    wind_speed, drift_speed = float(np.hypot(*wind_xy)), float(np.hypot(*drift_xy))
    assert wind_speed > 0, "zero mean wind in chip"
    return {
        "wind_m_s": wind_speed,
        "drift_m_s": drift_speed,
        "drift_wind_ratio_pct": 100.0 * drift_speed / wind_speed,
        "turning_right_deg": turning_right_deg(wind_xy, drift_xy),
    }


def wind_difference(wind_a: tuple[float, float], wind_b: tuple[float, float]) -> dict[str, float]:
    """Difference between two wind vectors (a minus b) in speed and direction.

    Args:
        wind_a: First wind (x, y) in EPSG:3413 components (e.g. CARRA2).
        wind_b: Second wind (x, y) (e.g. CARRA1-East).

    Returns:
        Speed difference (m/s), speed ratio a/b, direction difference (degrees, a minus b) and
        the length of the vector difference (m/s).
    """
    speed_a, speed_b = float(np.hypot(*wind_a)), float(np.hypot(*wind_b))
    assert speed_b > 0, "zero reference wind"
    return {
        "speed_diff_m_s": speed_a - speed_b,
        "speed_ratio": speed_a / speed_b,
        "direction_diff_deg": float(wrap_deg(direction_deg(*wind_a) - direction_deg(*wind_b))),
        "vector_diff_m_s": float(np.hypot(wind_a[0] - wind_b[0], wind_a[1] - wind_b[1])),
    }
