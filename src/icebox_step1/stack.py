"""Whole-area stack of one triplet: common window of three passes, validity, writing, quick-look."""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

PIXEL_M = 100.0
BLOCK_PX = 512
BANDS = (
    "sar_hh_gamma0",
    "sar_hv_gamma0",
    "incidence_angle_deg",
    "past_drift_u_m_s",
    "past_drift_v_m_s",
    "future_wind_u_m_s",
    "future_wind_v_m_s",
    "future_drift_u_m_s",
    "future_drift_v_m_s",
    "valid_sar",
    "icechart_ok",
    "past_dist_to_vector_km",
    "future_dist_to_vector_km",
)
CONVENTIONS = (
    "u = image columns (+x EPSG:3413), v = image rows (down, -y); "
    "past drift = forward velocity t-24 -> t at the positions at t"
)
LOOK_STEP = 8
LOOK_LIMITS_DB = (-18.88, -7.12)
USABLE_DIST_KM = 5.0  # "usable" = within 5 km of a good vector in both pairs
ARROW_STEP_PX = 200


def common_windows(
    sources: dict[str, rasterio.DatasetReader],
) -> tuple[dict[str, Window], rasterio.Affine]:
    """Exact pixel windows of the rectangle common to all passes (same 100 m grid).

    Args:
        sources: Role -> opened pass GeoTIFF (north-up, same CRS, pixel centres on the grid).

    Returns:
        (windows per role, transform of the common rectangle).

    Raises:
        ValueError: If the passes do not overlap.
    """
    assert len({s.crs.to_string() for s in sources.values()}) == 1, "passes differ in CRS"
    assert all(
        abs(s.transform.a - PIXEL_M) < 1e-6 and abs(s.transform.e + PIXEL_M) < 1e-6
        for s in sources.values()
    ), "passes are not on a 100 m north-up grid"
    left = max(s.bounds.left for s in sources.values())
    right = min(s.bounds.right for s in sources.values())
    bottom = max(s.bounds.bottom for s in sources.values())
    top = min(s.bounds.top for s in sources.values())
    if right <= left or top <= bottom:
        raise ValueError("the three passes do not overlap")
    windows = {}
    for role, src in sources.items():
        raw = from_bounds(left, bottom, right, top, src.transform)
        for value in (raw.col_off, raw.row_off, raw.width, raw.height):
            assert abs(value - round(value)) < 1e-6, f"{role}: window is not on whole pixels"
        windows[role] = Window(
            round(raw.col_off), round(raw.row_off), round(raw.width), round(raw.height)
        )
    first = next(iter(sources))
    return windows, sources[first].window_transform(windows[first])


def valid_in_all(images: list[np.ndarray]) -> np.ndarray:
    """Pixels with HH > 0, HV > 0 and incidence angle != 0 in ALL images.

    Args:
        images: Per image an array (3, H, W): HH, HV, incidence angle.

    Returns:
        Boolean mask (H, W).
    """
    valid = np.ones(images[0].shape[1:], bool)
    for img in images:
        assert img.shape[0] == 3 and img.shape[1:] == valid.shape, "unexpected pass window shape"
        valid &= (img[0] > 0) & (img[1] > 0) & (img[2] != 0)
    return valid


def write_stack(
    path: Path,
    layers: list[np.ndarray],
    crs: rasterio.crs.CRS,
    transform: rasterio.Affine,
    tags: dict[str, str],
) -> None:
    """Write the 13-band float32 stack (to `*.part`, then renamed).

    Args:
        path: Final GeoTIFF path.
        layers: One 2D array per band in `BANDS` order.
        crs: Coordinate reference system.
        transform: Affine transform.
        tags: Metadata tags (times, passes, settings).
    """
    assert len(layers) == len(BANDS), f"expected {len(BANDS)} layers, got {len(layers)}"
    height, width = layers[0].shape
    part = path.with_name(path.name + ".part")
    with rasterio.open(
        part,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=len(BANDS),
        dtype="float32",
        crs=crs,
        transform=transform,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=BLOCK_PX,
        blockysize=BLOCK_PX,
        BIGTIFF="IF_SAFER",
    ) as dst:
        for index, (name, layer) in enumerate(zip(BANDS, layers, strict=True), start=1):
            assert layer.shape == (height, width), f"{name}: shape {layer.shape}"
            dst.write(layer.astype("float32"), index)
            dst.set_band_description(index, name)
        dst.update_tags(conventions=CONVENTIONS, **tags)
    part.rename(path)


def quicklook(
    path: Path,
    title: str,
    hh: np.ndarray,
    usable: np.ndarray,
    drift_u: np.ndarray,
    drift_v: np.ndarray,
    wind_u: np.ndarray,
    wind_v: np.ndarray,
) -> None:
    """Save a quick-look PNG: HH in dB, usable area, future drift (red) and wind (white) arrows.

    Args:
        path: Output PNG.
        title: Figure title.
        hh: HH gamma0 (linear).
        usable: Boolean usable-area mask.
        drift_u: Future drift along columns (m/s).
        drift_v: Future drift along rows (m/s).
        wind_u: Future wind along columns (m/s).
        wind_v: Future wind along rows (m/s).
    """
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    height, width = hh.shape
    small = hh[::LOOK_STEP, ::LOOK_STEP]
    fig, axis = plt.subplots(figsize=(7, 7 * height / width + 0.5))
    with np.errstate(divide="ignore"):
        axis.imshow(
            np.where(small > 0, 10 * np.log10(small), np.nan),
            cmap="gray",
            vmin=LOOK_LIMITS_DB[0],
            vmax=LOOK_LIMITS_DB[1],
        )
    if usable.any():
        axis.contour(usable[::LOOK_STEP, ::LOOK_STEP], levels=[0.5], colors="yellow", linewidths=1)
    half = ARROW_STEP_PX // 2
    yy, xx = np.mgrid[half:height:ARROW_STEP_PX, half:width:ARROW_STEP_PX]
    sel = usable[yy, xx]
    axis.quiver(
        xx[sel] / LOOK_STEP,
        yy[sel] / LOOK_STEP,
        drift_u[yy, xx][sel],
        drift_v[yy, xx][sel],
        color="tab:red",
        angles="xy",
        width=0.003,
    )
    axis.quiver(
        xx[sel] / LOOK_STEP,
        yy[sel] / LOOK_STEP,
        wind_u[yy, xx][sel],
        wind_v[yy, xx][sel],
        color="white",
        angles="xy",
        width=0.002,
    )
    axis.set_title(title, fontsize=9)
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def write_json_atomic(data: dict, path: Path) -> None:
    """Write a dictionary as JSON via a `*.part` file.

    Args:
        data: JSON-serialisable dictionary.
        path: Final path.
    """
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2), encoding="utf-8")
    part.rename(path)
