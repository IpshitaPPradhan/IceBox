"""Task 13: tracked drift vectors and location attributes of every kept chip."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from loguru import logger
from pyproj import Transformer
from scipy.spatial import cKDTree
from tqdm import tqdm

from icebox_step1 import chips, drift, icechart
from icebox_unet.config import load_config, resolve_path, setup_logging

LAND_CODE = 157
TARGET = slice(len(chips.INPUT_BANDS), len(chips.INPUT_BANDS) + len(chips.TARGET_BANDS))


def stack_vectors(task: tuple[Path, str, pd.DataFrame]) -> list[dict]:
    """Vectors of the chips of one triplet (runs in a worker process)."""
    run_dir, trip_id, table = task
    with np.load(run_dir / "06_stacks" / "pm" / f"{trip_id}_future_pm.npz") as pm:
        keep = pm["keep"] & np.isfinite(pm["u"]) & np.isfinite(pm["v"])
        rows, cols = (
            np.rint(pm["pm_rows"][keep]).astype(int),
            np.rint(pm["pm_cols"][keep]).astype(int),
        )
        u, v = drift.displacement_to_velocity(pm["u"][keep], pm["v"][keep], float(pm["dt_seconds"]))
    out_dir = run_dir / "07_chips" / "vectors"
    results = []
    for chip in table.itertuples():
        r, c = rows - int(chip.row), cols - int(chip.col)
        inside = (r >= 0) & (r < chips.CHIP_PX) & (c >= 0) & (c < chips.CHIP_PX)
        cr, cc, cu, cv = (
            r[inside],
            c[inside],
            u[inside].astype("float32"),
            v[inside].astype("float32"),
        )
        np.savez_compressed(out_dir / f"{chip.chip_id}.npz", rows=cr, cols=cc, u=cu, v=cv)
        with rasterio.open(run_dir / "07_chips" / "chips" / trip_id / f"{chip.chip_id}.tif") as src:
            field = src.read(list(range(TARGET.start + 1, TARGET.stop + 1)))
        diff = np.hypot(field[0, cr, cc] - cu, field[1, cr, cc] - cv)
        results.append(
            {
                "chip_id": chip.chip_id,
                "n_vectors": int(inside.sum()),
                "field_minus_vector": float(np.median(diff)),
            }
        )
    return results


def chart_distances(chips_table: pd.DataFrame, chart: xr.Dataset, chart_xy: tuple) -> pd.DataFrame:
    """Distance (km) from each chip centre to the nearest land and open-water chart cell at t."""
    to_xy = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    cx, cy = to_xy.transform(
        chips_table["centre_lon"].to_numpy(), chips_table["centre_lat"].to_numpy()
    )
    times = pd.to_datetime(chips_table["trip_id"], format="%Y%m%dT%H%M")
    chart_times = icechart.nearest_chart_times(chart["time"].values, list(times))
    gx, gy = chart_xy[0].ravel(), chart_xy[1].ravel()
    land = cKDTree(np.c_[gx, gy][chart["sic"].isel(time=0).values.ravel() == LAND_CODE])
    dist_land = land.query(np.c_[cx, cy])[0] / 1000
    dist_water = np.full(len(chips_table), np.nan)
    for when in sorted(set(chart_times)):
        values = chart["sic"].sel(time=when).values.ravel()
        water = np.isfinite(values) & (values <= icechart.SIC_MIN)
        pick = np.array([t == when for t in chart_times])
        if water.any():
            dist_water[pick] = (
                cKDTree(np.c_[gx, gy][water]).query(np.c_[cx[pick], cy[pick]])[0] / 1000
            )
    return pd.DataFrame(
        {
            "chip_id": chips_table["chip_id"],
            "dist_land_km": dist_land.round(1),
            "dist_open_water_km": dist_water.round(1),
        }
    )


def main() -> None:
    """Extract vectors and attributes for every run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--icechart", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", 4)))
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config, "13_chip_vectors")
    chart = xr.open_dataset(args.icechart)
    chart_xy = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True).transform(
        chart["lon"].values, chart["lat"].values
    )
    root = resolve_path(config["chips_root"])
    for run in config["runs"]:
        run_dir = root / run
        index = pd.read_csv(run_dir / "07_chips" / "chips_index.csv", dtype={"trip_id": str})
        kept = index[index["kept"].astype(bool)]
        (run_dir / "07_chips" / "vectors").mkdir(exist_ok=True)
        tasks = [(run_dir, trip, table) for trip, table in kept.groupby("trip_id")]
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            for part in tqdm(
                pool.map(stack_vectors, tasks), total=len(tasks), desc=run, mininterval=30
            ):
                rows += part
        table = pd.DataFrame(rows).merge(chart_distances(kept, chart, chart_xy), on="chip_id")
        table.to_csv(run_dir / "07_chips" / "chip_attributes.csv", index=False)
        logger.info(
            f"{run}: {len(table)} chips, "
            f"median {table['n_vectors'].median():.0f} vectors per chip, "
            f"median |field - vector| {table['field_minus_vector'].median():.4f} m/s, "
            f"land {table['dist_land_km'].median():.0f} km, "
            f"open water {table['dist_open_water_km'].median():.0f} km"
        )


if __name__ == "__main__":
    main()
