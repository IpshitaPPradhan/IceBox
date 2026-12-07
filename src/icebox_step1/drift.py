
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from scipy import ndimage as nd

PIXEL_M = 100.0
POL_MODE = "HV+HH"
GRID_STEP_PX = 25
IMG_SIZE_PX = 25
MIN_BORDER_PX = 40
MAX_BORDER_PX = 80
QUALITY_RH_MIN = 4.0
ROGUE_PARAMS: dict[str, Any] = {
    "half": 2,
    "min_neigh": 3,
    "eps": 1.0,
    "thresh": 3.0,
    "max_spread": 10.0,
}


def get_template_centred(
    img: np.ndarray, c: float, r: float, a: float, s: int, rot_order: int = 0, **_kwargs: object
) -> np.ndarray:
    """
    Args:
        img: Image (uint8).
        c: Column of the template centre.
        r: Row of the template centre.
        a: Rotation angle in degrees.
        s: Template size in pixels.
        rot_order: Interpolation order of the rotation.

    Returns:
        Template of shape (s, s), uint8.
    """
    centre = np.array([int(s / 2.0)] * 2)
    angle = np.radians(a)
    transform = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offset = np.array([r, c]) - centre.dot(transform)
    return nd.affine_transform(
        img,
        transform.T,
        order=rot_order,
        offset=offset,
        output_shape=(s, s),
        cval=0.0,
        output=np.uint8,
    )


def load_tracker(code_dir: Path) -> ModuleType:
    """Import the dual-polarisation tracker and apply the template-centre fix.
    """
    assert (code_dir / "src" / "sea_ice_drift" / "adapted_dualPol.py").exists(), (
        f"{code_dir} does not contain src/sea_ice_drift/adapted_dualPol.py"
    )
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    # pylint: disable-next=import-outside-toplevel,import-error,no-name-in-module
    import src.sea_ice_drift.adapted_dualPol as adp  # type: ignore[import-not-found]  # noqa: PLC0415,E501

    adp.get_template = get_template_centred
    return adp


def displacement_to_velocity(
    du: np.ndarray, dv: np.ndarray, dt_s: float, pixel_m: float = PIXEL_M, forward: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pixel displacements into velocities in m/s.

    Args:
        du: Displacement along image columns (pixels) between the two images.
        dv: Displacement along image rows (pixels).
        dt_s: Absolute time difference of the two images in seconds.
        pixel_m: Pixel size in metres.
        forward: False for a backward pair (t -> t-24): the sign is flipped so that the result
            is the forward velocity (t-24 -> t).

    Returns:
        (u, v) in m/s along image columns and rows.
    """
    assert dt_s > 0, f"dt must be positive, got {dt_s}"
    sign = 1.0 if forward else -1.0
    return sign * du * pixel_m / dt_s, sign * dv * pixel_m / dt_s


def good_vectors(r: np.ndarray, h: np.ndarray, rh_min: float = QUALITY_RH_MIN) -> np.ndarray:
    """Quality criterion `r * h > rh_min` (NaN counts as bad).

    Args:
        r: Maximum cross-correlation of the pattern match.
        h: Hessian measure of the match.
        rh_min: Threshold.

    Returns:
        Boolean mask of good vectors.
    """
    return np.nan_to_num(r * h) > rh_min


def rogue_filter(
    u: np.ndarray,
    v: np.ndarray,
    good: np.ndarray,
    half: int = 2,
    min_neigh: int = 3,
    eps: float = 1.0,
    thresh: float = 3.0,
    max_spread: float = 10.0,
    n_iter: int = 3,
) -> np.ndarray:
    """Normalised median test on the PM grid: drop vectors that disagree with their neighbours.

    Also drops vectors with too few neighbours and vectors in incoherent neighbourhoods.

    Args:
        u: Column displacement (pixels) on the PM grid.
        v: Row displacement (pixels) on the PM grid.
        good: Good-vector mask to start from.
        half: Half window size of the neighbourhood.
        min_neigh: Minimum number of good neighbours.
        eps: Normalisation offset (pixels).
        thresh: Maximum normalised residual.
        max_spread: Maximum median spread of the neighbours (pixels).
        n_iter: Maximum number of iterations.

    Returns:
        Boolean mask of kept vectors (subset of `good`).
    """
    keep = good.copy()
    ny, nx = u.shape
    offsets = [
        (dy, dx)
        for dy in range(-half, half + 1)
        for dx in range(-half, half + 1)
        if (dy, dx) != (0, 0)
    ]
    for _ in range(n_iter):
        u_k, v_k = np.where(keep, u, np.nan), np.where(keep, v, np.nan)
        pad_u, pad_v = (
            np.pad(u_k, half, constant_values=np.nan),
            np.pad(v_k, half, constant_values=np.nan),
        )
        nb_u = np.stack(
            [pad_u[half + dy : half + dy + ny, half + dx : half + dx + nx] for dy, dx in offsets]
        )
        nb_v = np.stack(
            [pad_v[half + dy : half + dy + ny, half + dx : half + dx + nx] for dy, dx in offsets]
        )
        count = np.isfinite(nb_u).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_u, med_v = np.nanmedian(nb_u, 0), np.nanmedian(nb_v, 0)
            spread = np.nanmedian(np.hypot(nb_u - med_u, nb_v - med_v), 0)
        residual = np.hypot(u_k - med_u, v_k - med_v)
        bad = keep & (
            (count < min_neigh) | ~(residual / (spread + eps) <= thresh) | ~(spread <= max_spread)
        )
        if not bad.any():
            break
        keep &= ~bad
    return keep


def dist_to_vectors_km(
    cols: np.ndarray,
    rows: np.ndarray,
    keep: np.ndarray,
    shape: tuple[int, int],
    pixel_m: float = PIXEL_M,
) -> np.ndarray:
    """Distance from every pixel to the nearest kept PM vector.

    Args:
        cols: Column positions of the PM grid points (pixels).
        rows: Row positions of the PM grid points (pixels).
        keep: Boolean mask of vectors to count.
        shape: Image shape (rows, columns).
        pixel_m: Pixel size in metres.

    Returns:
        float32 array of distances in km.
    """
    assert keep.any(), "no kept vector: the distance to the nearest vector is undefined"
    seeds = np.ones(shape, bool)
    rr = np.clip(np.round(rows[keep]).astype(int), 0, shape[0] - 1)
    cc = np.clip(np.round(cols[keep]).astype(int), 0, shape[1] - 1)
    seeds[rr, cc] = False
    return (nd.distance_transform_edt(seeds) * pixel_m / 1000).astype("float32")


def ft_minus_pm(
    c1: np.ndarray,
    r1: np.ndarray,
    du_ft: np.ndarray,
    dv_ft: np.ndarray,
    u_dense: np.ndarray,
    v_dense: np.ndarray,
) -> tuple[float, float]:
    """Median difference between feature-tracking vectors and the dense PM field at the same places.

    About +1 pixel with the original template cut; about 0 with the centre fix.

    Args:
        c1: FT start columns.
        r1: FT start rows.
        du_ft: FT column displacement (pixels).
        dv_ft: FT row displacement (pixels).
        u_dense: Dense PM column displacement.
        v_dense: Dense PM row displacement.

    Returns:
        (median column difference, median row difference) in pixels.
    """
    rr = np.clip(np.round(r1).astype(int), 0, u_dense.shape[0] - 1)
    cc = np.clip(np.round(c1).astype(int), 0, u_dense.shape[1] - 1)
    return float(np.median(du_ft - u_dense[rr, cc])), float(np.median(dv_ft - v_dense[rr, cc]))
