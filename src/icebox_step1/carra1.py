"""CARRA1-East 10 m wind (Lambert conformal NetCDF) on EPSG:3413."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import xarray as xr

from icebox_step1 import wind

N_STEPS = wind.WIND_STEPS
STEP_H = wind.ANALYSIS_DT_H
EDGE_SAMPLES = 20  # points per box side when testing whether a box lies inside the domain
MIN_POINTS_IN_BOX = 100


def month_file(base: Path, var: str, year: int, month: int) -> Path:
    """Path of a monthly CARRA1-East file.

    Returns:
        `<base>/<year>/an_<var>_<YYYYMM>.nc`.
    """
    return base / f"{year}" / f"an_{var}_{year}{month:02d}.nc"


def lambert_crs(ds: xr.Dataset) -> pyproj.CRS:
    """Build the CARRA1-East projection from the CF `Lambert_Conformal` variable.

    Returns:
        The projection (x/y in metres, as in the file).
    """
    lcc = ds["Lambert_Conformal"].attrs
    assert lcc["grid_mapping_name"] == "lambert_conformal_conic", "unexpected CARRA1 projection"
    return pyproj.CRS.from_proj4(
        f"+proj=lcc +lat_1={lcc['standard_parallel']} +lat_2={lcc['standard_parallel']} "
        f"+lat_0={lcc['latitude_of_projection_origin']} "
        f"+lon_0={lcc['longitude_of_central_meridian']} +x_0={lcc['false_easting']} "
        f"+y_0={lcc['false_northing']} +R={lcc['earth_radius']} +units=m +no_defs"
    )


def grid_in_3413(
    ds: xr.Dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pyproj.CRS]:
    """EPSG:3413 position of every CARRA1-East point and the directions of its grid axes.

    Returns:
        (x3413, y3413, ex, ey, crs): positions (ny, nx), unit grid axes (2, ny, nx) in
        EPSG:3413 components, and the Lambert projection.
    """
    crs = lambert_crs(ds)
    grid_x, grid_y = np.meshgrid(ds["x"].values.astype("float64"), ds["y"].values.astype("float64"))
    to_3413 = pyproj.Transformer.from_crs(crs, "EPSG:3413", always_xy=True)
    x3413, y3413 = to_3413.transform(grid_x, grid_y)
    ex = np.stack([np.gradient(x3413, axis=1), np.gradient(y3413, axis=1)])
    ey = np.stack([np.gradient(x3413, axis=0), np.gradient(y3413, axis=0)])
    ex /= np.hypot(ex[0], ex[1])
    ey /= np.hypot(ey[0], ey[1])
    return x3413, y3413, ex, ey, crs


def mean_wind_3413(
    base: Path, t: pd.Timestamp, ex: np.ndarray, ey: np.ndarray, steps: int = N_STEPS
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Mean of the 8 analyses starting at the one nearest to t, rotated to EPSG:3413 components.

    Returns:
        (wx, wy, first, last): components along +x and +y (y up) and the first and last
        analysis time.

    """
    t_utc = (
        pd.Timestamp(t).tz_convert("UTC").tz_localize(None)
        if pd.Timestamp(t).tzinfo
        else pd.Timestamp(t)
    )
    fields = {}
    for var in ("10u", "10v"):
        path = month_file(base, var, t_utc.year, t_utc.month)
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as ds:
            times = pd.DatetimeIndex(ds["time"].values)
            first = int(np.argmin(np.abs(times - t_utc)))
            if first + steps > len(times):
                raise ValueError(f"{steps} analyses from {times[first]} run past {path.name}")
            span = ds[var].isel(time=slice(first, first + steps)).squeeze()
            assert span.shape[0] == steps, f"unexpected CARRA1 field shape {span.shape}"
            fields[var] = span.mean("time").values.astype("float64")
            gaps = np.diff(times[first : first + steps]) / pd.Timedelta(hours=1)
            assert (gaps == STEP_H).all(), f"CARRA1 analyses are not {STEP_H} h apart"
            span_times = (str(times[first]), str(times[first + steps - 1]))
    wx, wy = wind.rotate_to_3413(fields["10u"], fields["10v"], ex, ey)
    return wx, wy, span_times[0], span_times[1]


def box_inside_domain(
    bounds: tuple[float, float, float, float], crs: pyproj.CRS, ds: xr.Dataset
) -> bool:
    """Whether a box given in EPSG:3413 lies fully inside the CARRA1-East grid.

    Returns:
        True if every sampled boundary point is inside the grid.
    """
    left, bottom, right, top = bounds
    line = np.linspace(0.0, 1.0, EDGE_SAMPLES)
    xs = np.r_[
        left + line * (right - left),
        np.full_like(line, right),
        left + line * (right - left),
        np.full_like(line, left),
    ]
    ys = np.r_[
        np.full_like(line, bottom),
        bottom + line * (top - bottom),
        np.full_like(line, top),
        bottom + line * (top - bottom),
    ]
    gx, gy = pyproj.Transformer.from_crs("EPSG:3413", crs, always_xy=True).transform(xs, ys)
    x, y = ds["x"].values, ds["y"].values
    return bool(
        (gx > x.min()).all()
        and (gx < x.max()).all()
        and (gy > y.min()).all()
        and (gy < y.max()).all()
    )
