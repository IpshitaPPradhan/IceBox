"""Task 15: CARRA2 mean wind for days 1 to 3 after t on every chip of one split."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from loguru import logger
from rasterio import Affine
from tqdm import tqdm

from icebox_step1 import wind
from icebox_step1.config import load_config as load_stage1_config
from icebox_step1.config import resolve_path as resolve_stage1_path
from icebox_unet.config import experiment_dir, load_config, setup_logging
from icebox_unet.data import WIND, read_chip

DAYS = 3
COARSE = 16
REPO = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("carra2_wind", REPO / "05_carra2_wind.py")
carra2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(carra2)


def day_wind(start: pd.Timestamp, index: pd.DataFrame, cache, grid: dict, bounds: tuple) -> tuple:
    """Mean wind (EPSG:3413 x, y components) of the 8 analyses from `start`, cropped to `bounds`."""
    x, y, ex, ey = grid["x"], grid["y"], grid["ex"], grid["ey"]
    x0, y0, x1, y1 = bounds
    m = carra2.MARGIN_M
    near = (x > x0 - m) & (x < x1 + m) & (y > y0 - m) & (y < y1 + m)
    rows, cols = np.where(near.any(axis=1))[0], np.where(near.any(axis=0))[0]
    sel = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    chosen = wind.select_analyses(index, start)
    offset = abs(chosen["time"].iloc[0] - start)
    if offset > pd.Timedelta(hours=2):
        raise ValueError(f"nearest CARRA2 analysis is {offset} from {start}")
    fields = [
        cache.get(str(f), int(p)) for f, p in zip(chosen["file"], chosen["position"], strict=True)
    ]
    u = np.mean([f[0][sel] for f in fields], axis=0)
    v = np.mean([f[1][sel] for f in fields], axis=0)
    wx, wy = wind.rotate_to_3413(u, v, ex[:, sel[0], sel[1]], ey[:, sel[0], sel[1]])
    return x[sel], y[sel], wx, wy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--stage1-config", type=Path, required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config, "15_wind_days")
    exp = experiment_dir(config)
    out_dir = exp / "wind_days"
    out_dir.mkdir(exist_ok=True)
    chips = pd.read_csv(exp / "chips.csv", keep_default_na=False, dtype={"trip_id": str})
    chips = chips[chips["split"] == args.split].sort_values("trip_id")
    t0 = pd.to_datetime(chips["trip_id"], format="%Y%m%dT%H%M")

    stage1 = load_stage1_config(args.stage1_config)
    all_files = sorted(resolve_stage1_path(stage1["carra2_dir"]).glob("*.grib"))
    start, end = t0.min() - pd.Timedelta(days=1), t0.max() + pd.Timedelta(days=DAYS + 1)
    files = wind.files_for_period(all_files, f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}")
    datasets = carra2.open_files(files)
    index = wind.build_index({n: d["time"].values for n, d in datasets.items()})
    x, y, _ = carra2.check_grid(datasets, carra2.read_grib_keys(files[0]))
    ex, ey = wind.grid_axes(x, y)
    grid = {"x": x, "y": y, "ex": ex, "ey": ey}
    cache = carra2.FieldCache(datasets)
    logger.info(f"{len(chips)} chips, CARRA2 {index['time'].iloc[0]} .. {index['time'].iloc[-1]}")

    diffs, failed = [], []
    for (_, chip), when in tqdm(
        list(zip(chips.iterrows(), t0, strict=True)), desc="wind days", mininterval=30
    ):
        with rasterio.open(chip["file"]) as src:
            transform, height, width, bounds = src.transform, src.height, src.width, src.bounds
        coarse = transform * Affine.scale(COARSE)
        shape = (height // COARSE, width // COARSE)
        u_days, v_days = [], []
        try:
            for k in range(DAYS):
                cx, cy, wx, wy = day_wind(
                    when + pd.Timedelta(days=k), index, cache, grid, tuple(bounds)
                )
                u, v = wind.interpolate_to_stack(
                    cx, cy, wx, wy, coarse, shape, pixel_m=100.0 * COARSE, step=1
                )
                u_days.append(u)
                v_days.append(v)
        except ValueError as error:
            failed.append(chip["chip_id"])
            logger.warning(f"{chip['chip_id']}: {error}")
            continue
        np.savez_compressed(
            out_dir / f"{chip['chip_id']}.npz", u=np.stack(u_days), v=np.stack(v_days)
        )
        band = read_chip(Path(chip["file"]))[list(WIND)]
        block = band.reshape(2, shape[0], COARSE, shape[1], COARSE).mean(axis=(2, 4))
        diffs.append(float(np.nanmean(np.hypot(block[0] - u_days[0], block[1] - v_days[0]))))
    logger.info(
        f"wrote {len(diffs)} chips, {len(failed)} without CARRA2 for all {DAYS} days; "
        f"day 1 against the chip wind band: median |difference| {np.median(diffs):.3f} m/s"
    )


if __name__ == "__main__":
    main()
