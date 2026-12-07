"""Task 05: CARRA2 future-mean 10 m wind per triplet, rotated to EPSG:3413 axes.
"""

# %%
import json
import sys
from collections import OrderedDict
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import Polygon, box
from tqdm import tqdm

from icebox_step1 import wind
from icebox_step1.catalogue import write_csv_atomic
from icebox_step1.config import REPO_ROOT, load_config, resolve_path, run_dir, setup_logging
from icebox_step1.triplets import load_triplets

TASK_NAME = "05_carra2_wind"
TASK_FOLDER = "05_wind"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
MARGIN_M = 50_000.0  # CARRA2 points kept around the common area (interpolation margin)
FIELD_CACHE_SIZE = 16  # analyses kept in memory (~65 MB each)
GRIB_KEYS = (
    "gridType",
    "orientationOfTheGridInDegrees",
    "iScansNegatively",
    "jScansPositively",
    "resolutionAndComponentFlags",
    "Ni",
    "Nj",
    "DxInMetres",
    "DyInMetres",
)


# %%
def read_grib_keys(path: Path, keys: tuple[str, ...] = GRIB_KEYS) -> dict:
    with open(path, "rb") as handle:
        message = eccodes.codes_grib_new_from_file(handle)
        try:
            return {
                k: eccodes.codes_get(message, k)
                for k in keys
                if eccodes.codes_is_defined(message, k)
            }
        finally:
            eccodes.codes_release(message)


def open_files(files: list[Path]) -> dict[str, xr.Dataset]:
    datasets = {}
    for path in files:
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
        assert {"u10", "v10"} <= set(ds.data_vars), f"{path.name}: variables {list(ds.data_vars)}"
        assert ds["u10"].dims == ("time", "y", "x"), f"{path.name}: dims {ds['u10'].dims}"
        datasets[path.name] = ds
    return datasets


def check_grid(datasets: dict[str, xr.Dataset], keys: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Check that all files share one polar-stereographic grid and return its EPSG:3413 points.
    """
    first = next(iter(datasets.values()))
    lat = first["latitude"].values
    lon = wind.wrap_deg(first["longitude"].values)
    for name, ds in datasets.items():
        assert ds["u10"].shape[1:] == lat.shape, f"{name}: grid shape differs"
        assert np.array_equal(ds["latitude"].values, lat), f"{name}: latitudes differ"
    assert keys["gridType"] == "polar_stereographic", f"gridType {keys['gridType']}"
    assert keys["jScansPositively"] == 1, "unexpected scan direction (j)"
    flags = int(keys["resolutionAndComponentFlags"])
    assert flags & wind.UV_RELATIVE_TO_GRID_FLAG, (
        f"resolutionAndComponentFlags={flags}: u/v are NOT grid-relative; the rotation must change"
    )
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True).transform(lon, lat)
    ex, _ = wind.grid_axes(x, y, bool(keys["iScansNegatively"]))
    mean_deg, spread_deg = wind.axis_direction_stats(ex)
    implied = wind.implied_orientation_deg(mean_deg)
    stated = float(wind.wrap_deg(keys["orientationOfTheGridInDegrees"]))
    checks = {
        "grid_x_axis_deg_on_3413": mean_deg,
        "grid_x_axis_max_deviation_deg": spread_deg,
        "orientation_implied_deg": implied,
        "orientation_grib_deg": stated,
        "uv_relative_to_grid": True,
        "grid_shape": list(lat.shape),
    }
    logger.info(
        f"check 1: grid x axis on EPSG:3413 = {mean_deg:+.3f} deg, max deviation over the "
        f"domain {spread_deg:.3f} deg (limit {wind.GRID_AXIS_SPREAD_MAX_DEG})"
    )
    logger.info(
        f"check 2: orientation implied {implied:+.3f} deg, GRIB {stated:+.3f} deg "
        f"(limit {wind.ORIENTATION_TOL_DEG})"
    )
    assert spread_deg < wind.GRID_AXIS_SPREAD_MAX_DEG, "grid axis direction is not uniform"
    assert abs(float(wind.wrap_deg(implied - stated))) < wind.ORIENTATION_TOL_DEG, (
        "implied orientation does not match the GRIB key"
    )
    return x, y, checks


def domain_polygon(x: np.ndarray, y: np.ndarray) -> Polygon:
    ring = np.concatenate(
        [
            np.stack([x[0, :], y[0, :]], 1),
            np.stack([x[:, -1], y[:, -1]], 1),
            np.stack([x[-1, ::-1], y[-1, ::-1]], 1),
            np.stack([x[::-1, 0], y[::-1, 0]], 1),
        ]
    )
    return Polygon(ring)


# %%
class FieldCache:  # pylint: disable=too-few-public-methods
    """Small LRU cache of full-grid (u10, v10) fields per analysis."""

    def __init__(self, datasets: dict[str, xr.Dataset], size: int = FIELD_CACHE_SIZE) -> None:
        self.datasets = datasets
        self.size = size
        self.fields: OrderedDict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, file: str, position: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (u10, v10) of one analysis as float64 arrays.
        """
        key = (file, position)
        if key not in self.fields:
            ds = self.datasets[file]
            u = ds["u10"].isel(time=position).values.astype("float64")
            v = ds["v10"].isel(time=position).values.astype("float64")
            assert np.isfinite(u).all() and np.isfinite(v).all(), f"{key}: non-finite wind"
            self.fields[key] = (u, v)
            if len(self.fields) > self.size:
                self.fields.popitem(last=False)
        self.fields.move_to_end(key)
        return self.fields[key]


def triplet_wind(
    row: pd.Series,
    index: pd.DataFrame,
    cache: FieldCache,
    x: np.ndarray,
    y: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    domain: Polygon,
) -> dict:
    """Compute the future-mean wind of one triplet on the CARRA2 points around its common area.
    """
    area = wkt.loads(row["overlap_wkt_3413"])
    x0, y0, x1, y1 = area.bounds
    window = box(x0 - MARGIN_M, y0 - MARGIN_M, x1 + MARGIN_M, y1 + MARGIN_M)
    if not domain.contains(window):
        raise ValueError("common area (+ margin) is not inside the CARRA2 domain")
    chosen = wind.select_analyses(index, pd.Timestamp(row["t"]))
    near = (x > x0 - MARGIN_M) & (x < x1 + MARGIN_M) & (y > y0 - MARGIN_M) & (y < y1 + MARGIN_M)
    rows, cols = np.where(near.any(axis=1))[0], np.where(near.any(axis=0))[0]
    sel = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    fields = [
        cache.get(str(file), int(pos))
        for file, pos in zip(chosen["file"], chosen["position"], strict=True)
    ]
    u_mean = np.mean([f[0][sel] for f in fields], axis=0)
    v_mean = np.mean([f[1][sel] for f in fields], axis=0)
    wx, wy = wind.rotate_to_3413(u_mean, v_mean, ex[:, sel[0], sel[1]], ey[:, sel[0], sel[1]])
    return {
        "x": x[sel].astype("float32"),
        "y": y[sel].astype("float32"),
        "wx": wx.astype("float32"),
        "wy": wy.astype("float32"),
        "first": str(chosen["time"].iloc[0]),
        "last": str(chosen["time"].iloc[-1]),
    }


def triplet_id(t: str) -> str:
    """Triplet identifier from the middle pass time, e.g. `20190406T0742`.

    Args:
        t: Middle pass time string.

    Returns:
        Identifier `YYYYMMDDTHHMM`.
    """
    return pd.Timestamp(t).strftime("%Y%m%dT%H%M")


# %%
def main(config_path: Path) -> int:
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 05 start, config={config_path}, log={log_file}")
    assert config["wind_steps"] == wind.WIND_STEPS, "wind_steps differs from the code constant"
    base = run_dir(config)
    out_dir = base / TASK_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    all_files = sorted(resolve_path(config["carra2_dir"]).glob("*.grib"))
    files = wind.files_for_period(all_files, config["period_start"], config["period_end"])
    assert files, f"no CARRA2 GRIB files for the run period in {config['carra2_dir']}"
    logger.info(f"CARRA2 files used: {[f.name for f in files]} (of {len(all_files)} in the folder)")
    datasets = open_files(files)
    index = wind.build_index({n: ds["time"].values for n, ds in datasets.items()})
    write_csv_atomic(index, out_dir / "carra2_index.csv")
    logger.info(
        f"analyses: {len(index)} from {index['time'].iloc[0]} to {index['time'].iloc[-1]} "
        f"({wind.ANALYSIS_DT_H} h apart, no gaps)"
    )
    x, y, checks = check_grid(datasets, read_grib_keys(files[0]))
    (out_dir / "grid_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    ex, ey = wind.grid_axes(x, y)
    domain = domain_polygon(x, y)
    cache = FieldCache(datasets)

    triplets = load_triplets(base / "02_triplets" / f"triplets_{config['run_name']}.csv")
    ids = [triplet_id(t) for t in triplets["t"]]
    assert len(set(ids)) == len(ids), "triplet identifiers are not unique"
    summary, failures = [], []
    for trip_id, (_, row) in tqdm(
        list(zip(ids, triplets.iterrows(), strict=True)), desc="wind", mininterval=10
    ):
        out = out_dir / f"wind_{trip_id}.npz"
        try:
            result = triplet_wind(row, index, cache, x, y, ex, ey, domain)
            speed = np.hypot(result["wx"], result["wy"])
            assert np.isfinite(speed).all() and speed.max() < wind.MAX_PLAUSIBLE_WIND_M_S, (
                f"implausible wind, max {speed.max():.1f} m/s"
            )
            part = out.with_name(out.name + ".part")
            with open(part, "wb") as handle:
                np.savez_compressed(handle, **result)
            part.rename(out)
        except (ValueError, AssertionError) as error:
            logger.error(f"triplet {trip_id}: {error}")
            failures.append((trip_id, str(error)))
            continue
        summary.append(
            {
                "triplet_id": trip_id,
                "t": row["t"],
                "first_analysis": result["first"],
                "last_analysis": result["last"],
                "n_points": result["wx"].size,
                "mean_speed_m_s": float(speed.mean()),
                "max_speed_m_s": float(speed.max()),
            }
        )
        logger.info(
            f"triplet {trip_id}: analyses {result['first']} ... {result['last']}, "
            f"{result['wx'].size} points, mean speed {speed.mean():.2f} m/s"
        )
    write_csv_atomic(pd.DataFrame(summary), out_dir / "wind_triplets.csv")
    logger.info(f"wind written for {len(summary)} of {len(ids)} triplets; failures={len(failures)}")
    for trip_id, message in failures:
        logger.error(f"missing wind for {trip_id}: {message}")
    return 1 if failures else 0


# %%
if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG))

# %%
