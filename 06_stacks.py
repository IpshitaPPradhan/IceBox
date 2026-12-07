"""Task 06: whole-area stack per triplet (drift past/future, wind, ice chart, SAR) + PM vectors.

Usage: python 06_stacks.py [config.json] [--limit N] [--only TRIPLET_ID] [--shard K/N]
For every triplet of task 02 whose three passes (task 04) and wind (task 05) exist:
common rectangle of the passes -> FT + PM (HV+HH) for the past pair
(t -> t-24) and the future pair (t -> t+24) -> velocities in m/s (past stored as FORWARD
velocity) -> distance to the nearest good vector -> CARRA2 wind on the grid -> ice-chart rule
-> 13-band stack.
Outputs in `<run>/06_stacks/`: `<id>_stack.tif`, `<id>_look.png`, `<id>_stack.json`,
`pm/<id>_{past,future}_pm.npz`, and `stacks_index.csv`.
"""

# %%
import argparse
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from loguru import logger
from pyproj import Transformer
from tqdm import tqdm

from icebox_step1 import drift, icechart, wind
from icebox_step1 import stack as stk
from icebox_step1.catalogue import write_csv_atomic
from icebox_step1.config import (
    REPO_ROOT,
    drift_code_dir,
    in_shard,
    load_config,
    parse_shard,
    pass_search_dirs,
    resolve_path,
    run_dir,
    scratch_dir,
    setup_logging,
)
from icebox_step1.snap import find_pass, pass_name
from icebox_step1.triplets import load_triplets

TASK_NAME = "06_stacks"
TASK_FOLDER = "06_stacks"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
ROLES = ("t_minus_24", "t", "t_plus_24")
ROLE_SUFFIX = {"t_minus_24": "minus", "t": "zero", "t_plus_24": "plus"}
# On a batch node cpu_count() is the whole node, so jobs set ICEBOX_THREADS to their slot count.
THREADS = int(
    os.environ.get("ICEBOX_THREADS", max(1, min(8, (multiprocessing.cpu_count() or 2) - 1)))
)
STACK_ESTIMATE_GB = 8.0  # working space + stack of the largest triplet
EXPECTED_DT_H = 24.0


# %%
def pass_file(row: pd.Series, role: str, search_dirs: list[Path]) -> Path:
    name = pass_name(row[f"names_{ROLE_SUFFIX[role]}"].split(";"))
    found = find_pass(name, search_dirs)
    return found if found is not None else search_dirs[0] / f"{name}_g0_3413.tif"


def stack_done(out_dir: Path, trip_id: str) -> bool:
    """A triplet is finished only if both its stack GeoTIFF and its JSON exist.
    """
    return (out_dir / f"{trip_id}_stack.tif").exists() and (
        out_dir / f"{trip_id}_stack.json"
    ).exists()


def track_pair(
    adp: object,
    files: tuple[Path, Path],
    times: tuple[pd.Timestamp, pd.Timestamp],
    config: dict,
    pm_path: Path,
) -> dict:
    """FT + PM between two overlap images, vector filter, dense field and distance map.

    Args:
        adp: Dual-polarisation tracker module (from `drift.load_tracker`).
        files: (start image, end image) 4-band GeoTIFFs (HH, HV, angle, mask).
        times: (start time, end time).
        config: Run configuration.
        pm_path: Where the raw PM vectors are saved (`*.npz`).

    Returns:
        Dict with dense displacement `du`, `dv` (pixels), `dist_km`, vector counts and FT-minus-PM.
    """
    sid = adp.SeaIceDriftFromTiff(  # type: ignore[attr-defined]
        str(files[0]),
        str(files[1]),
        time1=times[0].to_pydatetime(),
        time2=times[1].to_pydatetime(),
        pixel_size_m=config["pixel_m"],
        pol_mode=config["pol_mode"],
    )
    c1, r1, du_ft, dv_ft = sid.get_drift_FT()
    u, v, a, r, h, cols, rows = sid.get_drift_PM(
        grid_step_pix=config["grid_step"],
        img_size=config["img_size"],
        min_border=config["min_border"],
        max_border=config["max_border"],
        threads=THREADS,
    )
    good = drift.good_vectors(r, h, config["quality_rh_min"])
    keep = (
        drift.rogue_filter(np.nan_to_num(u), np.nan_to_num(v), good, **drift.ROGUE_PARAMS)
        if config["use_rogue_filter"]
        else good
    )
    assert keep.any(), f"no good PM vector between {times[0]} and {times[1]}"
    dt_s = (times[1] - times[0]).total_seconds()
    np.savez_compressed(
        pm_path,
        u=u,
        v=v,
        a=a,
        r=r,
        h=h,
        good=good,
        keep=keep,
        pm_cols=cols,
        pm_rows=rows,
        dt_seconds=dt_s,
        n_ft=len(c1),
    )
    shape = sid.n1[1].shape
    du, dv = sid.interpolate_to_dense_image_grid(
        cols, rows, u, v, good_mask=keep, img_shape=shape, method="linear", fill_method="nearest"
    )
    ft_cols, ft_rows = drift.ft_minus_pm(c1, r1, du_ft, dv_ft, du, dv)
    return {
        "du": du,
        "dv": dv,
        "dist_km": drift.dist_to_vectors_km(cols, rows, keep, shape),
        "n_good": int(good.sum()),
        "n_keep": int(keep.sum()),
        "n_ft": len(c1),
        "ft_minus_pm_cols": ft_cols,
        "ft_minus_pm_rows": ft_rows,
        "dt_s": dt_s,
    }


def make_overlap_files(
    files: dict[str, Path], tmp_dir: Path, trip_id: str
) -> tuple[dict[str, Path], rasterio.Affine, rasterio.crs.CRS, np.ndarray, np.ndarray]:
    """Cut the common rectangle of the three passes and write the 4-band tracker inputs.
    """
    sources = {role: rasterio.open(path) for role, path in files.items()}
    try:
        windows, transform = stk.common_windows(sources)
        images = {role: src.read(window=windows[role]) for role, src in sources.items()}
        crs = sources["t"].crs
    finally:
        for src in sources.values():
            src.close()
    valid = stk.valid_in_all(list(images.values()))
    assert valid.any(), "no pixel is valid in all three images"
    height, width = valid.shape
    out = {}
    for role, img in images.items():
        out[role] = tmp_dir / f"{trip_id}_overlap_{role}.tif"
        with rasterio.open(
            out[role],
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=4,
            dtype="float32",
            crs=crs,
            transform=transform,
            tiled=True,
            BIGTIFF="IF_SAFER",
        ) as dst:
            dst.write(np.concatenate([img, valid[None].astype("float32")]))
    return out, transform, crs, valid, images["t"]


# %%
def process_triplet(
    row: pd.Series,
    config: dict,
    adp: object,
    chart: xr.Dataset,
    chart_xy: tuple[np.ndarray, np.ndarray],
    base: Path,
    out_dir: Path,
) -> dict:
    """Build the stack of one triplet and return its index row.
    """
    start = time.time()
    times = {role: pd.Timestamp(row[role]) for role in ROLES}
    trip_id = times["t"].strftime("%Y%m%dT%H%M")
    dt_past = (times["t"] - times["t_minus_24"]).total_seconds()
    dt_future = (times["t_plus_24"] - times["t"]).total_seconds()
    for dt_s in (dt_past, dt_future):
        assert abs(dt_s / 3600 - EXPECTED_DT_H) <= config["triplet_tol_h"], f"gap {dt_s / 3600} h"
    files = {
        role: pass_file(row, role, pass_search_dirs(config)) for role in ROLES
    }
    missing = [str(p) for p in files.values() if not p.exists()]
    assert not missing, f"missing pass files: {missing}"
    logger.info(f"{trip_id}: pass files " + ", ".join(f"{r}={p}" for r, p in files.items()))
    wind_file = base / "05_wind" / f"wind_{trip_id}.npz"
    assert wind_file.exists(), f"missing wind file {wind_file}"

    tmp_dir = scratch_dir(config, out_dir)
    overlap, transform, crs, valid, sar_t = make_overlap_files(files, tmp_dir, trip_id)
    shape = valid.shape
    logger.info(
        f"{trip_id}: common area {shape[1]} x {shape[0]} px, valid {valid.sum() / 100:,.0f} km2"
    )
    try:
        (out_dir / "pm").mkdir(exist_ok=True)
        past = track_pair(
            adp,
            (overlap["t"], overlap["t_minus_24"]),
            (times["t"], times["t_minus_24"]),
            config,
            out_dir / "pm" / f"{trip_id}_past_pm.npz",
        )
        future = track_pair(
            adp,
            (overlap["t"], overlap["t_plus_24"]),
            (times["t"], times["t_plus_24"]),
            config,
            out_dir / "pm" / f"{trip_id}_future_pm.npz",
        )
    finally:
        for path in overlap.values():
            path.unlink(missing_ok=True)
    past_u, past_v = drift.displacement_to_velocity(past["du"], past["dv"], dt_past, forward=False)
    fut_u, fut_v = drift.displacement_to_velocity(future["du"], future["dv"], dt_future)
    logger.info(
        f"{trip_id}: drift done, good vectors past/future {past['n_good']}/{future['n_good']}, "
        f"FT-PM past ({past['ft_minus_pm_cols']:+.2f}, {past['ft_minus_pm_rows']:+.2f}) px, "
        f"future ({future['ft_minus_pm_cols']:+.2f}, {future['ft_minus_pm_rows']:+.2f}) px"
    )

    with np.load(wind_file) as data:
        wind_u, wind_v = wind.interpolate_to_stack(
            data["x"], data["y"], data["wx"], data["wy"], transform, shape
        )
        wind_span = (str(data["first"]), str(data["last"]))
    chart_times = icechart.nearest_chart_times(chart["time"].values, [times[r] for r in ROLES])
    fields = [chart["sic"].sel(time=ct).values for ct in chart_times]
    ice = icechart.chart_ok_mask(fields, chart_xy[0], chart_xy[1], transform, shape)

    layers = [
        sar_t[0],
        sar_t[1],
        sar_t[2],
        past_u,
        past_v,
        wind_u,
        wind_v,
        fut_u,
        fut_v,
        valid.astype("float32"),
        ice,
        past["dist_km"],
        future["dist_km"],
    ]
    stack_path = out_dir / f"{trip_id}_stack.tif"
    tags = {
        "trip_id": trip_id,
        "times": ", ".join(f"{r}={times[r]}" for r in ROLES),
        "passes": ";".join(p.name for p in files.values()),
        "pol_mode": config["pol_mode"],
        "wind": f"CARRA2 mean of {config['wind_steps']} analyses {wind_span[0]} .. {wind_span[1]}",
        "ice_charts": ";".join(str(ct)[:10] for ct in chart_times),
        "use_rogue_filter": str(config["use_rogue_filter"]),
        "icechart_rule": f"{icechart.SIC_MIN} < sic <= {icechart.SIC_MAX} at all three dates",
    }
    stk.write_stack(stack_path, layers, crs, transform, tags)
    usable = (
        valid
        & (ice > 0)
        & (past["dist_km"] <= stk.USABLE_DIST_KM)
        & (future["dist_km"] <= stk.USABLE_DIST_KM)
    )
    stk.quicklook(
        out_dir / f"{trip_id}_look.png",
        f"{trip_id}: usable area (yellow), future drift (red), wind (white)",
        sar_t[0],
        usable,
        fut_u,
        fut_v,
        wind_u,
        wind_v,
    )
    speed = np.hypot(fut_u, fut_v)[usable]
    result = {
        "trip_id": trip_id,
        **{f"time_{r}": str(times[r]) for r in ROLES},
        "satellites": row["satellites"],
        "width_px": shape[1],
        "height_px": shape[0],
        "valid_km2": round(valid.sum() / 100),
        "icechart_ok_km2": round(float((valid & (ice > 0)).sum()) / 100),
        "usable_km2": round(usable.sum() / 100),
        "median_future_speed_m_s": float(np.median(speed)) if speed.size else float("nan"),
        "pm_good_past": past["n_good"],
        "pm_good_future": future["n_good"],
        "pm_kept_past": past["n_keep"],
        "pm_kept_future": future["n_keep"],
        "n_ft_past": past["n_ft"],
        "n_ft_future": future["n_ft"],
        "ft_minus_pm_cols_past": past["ft_minus_pm_cols"],
        "ft_minus_pm_rows_past": past["ft_minus_pm_rows"],
        "ft_minus_pm_cols_future": future["ft_minus_pm_cols"],
        "ft_minus_pm_rows_future": future["ft_minus_pm_rows"],
        "dt_past_h": round(dt_past / 3600, 3),
        "dt_future_h": round(dt_future / 3600, 3),
        "wind_first": wind_span[0],
        "wind_last": wind_span[1],
        "ice_charts": tags["ice_charts"],
        "stack": str(stack_path),
        "stack_MB": round(stack_path.stat().st_size / 1e6),
        "minutes": round((time.time() - start) / 60, 2),
    }
    stk.write_json_atomic(result, out_dir / f"{trip_id}_stack.json")
    logger.info(f"{trip_id}: stack written {result}")
    return result


def main(
    config_path: Path,
    limit: int | None = None,
    only: str | None = None,
    shard_text: str | None = None,
) -> int:
    multiprocessing.set_start_method("fork", force=True)
    config = load_config(config_path)
    shard = parse_shard(shard_text)
    log_file = setup_logging(config, TASK_NAME, f"_shard{shard[0]}of{shard[1]}" if shard else "")
    logger.info(
        f"task 06 start, config={config_path}, log={log_file}, limit={limit}, only={only}, "
        f"shard={shard_text}, "
        f"threads={THREADS}"
    )
    base = run_dir(config)
    out_dir = base / TASK_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    triplets = load_triplets(base / "02_triplets" / f"triplets_{config['run_name']}.csv")
    triplets = triplets.sort_values("t").reset_index(drop=True)
    ids = [pd.Timestamp(t).strftime("%Y%m%dT%H%M") for t in triplets["t"]]
    todo = [
        (i, row)
        for position, (i, (_, row)) in enumerate(zip(ids, triplets.iterrows(), strict=True))
        if (only is None or i == only) and in_shard(position, shard) and not stack_done(out_dir, i)
    ]
    json_only = [i for i, _ in todo if (out_dir / f"{i}_stack.json").exists()]
    logger.info(
        f"triplets={len(ids)}, to do={len(todo)}, of which JSON but no stack TIFF={len(json_only)}"
    )
    if json_only:
        logger.warning(f"stack TIFF missing for {len(json_only)} triplets with a JSON: {json_only}")
    adp = drift.load_tracker(drift_code_dir(config))
    chart = xr.open_dataset(resolve_path(config["icechart_file"]))
    lon_c, lat_c = chart["lon"].values, chart["lat"].values
    chart_xy = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True).transform(
        lon_c, lat_c
    )
    failures = []
    for trip_id, row in tqdm(todo[:limit], desc="stacks", mininterval=10):
        free_gb = shutil.disk_usage(out_dir).free / 1024**3
        if free_gb < config["keep_free_gb"] + STACK_ESTIMATE_GB:
            logger.error(
                f"stopping: only {free_gb:.1f} GB free (keep_free_gb={config['keep_free_gb']} "
                f"+ {STACK_ESTIMATE_GB} GB working space)"
            )
            return 1
        try:
            process_triplet(row, config, adp, chart, chart_xy, base, out_dir)
        except Exception as error:  # pylint: disable=broad-exception-caught
            logger.error(f"{trip_id}: FAILED: {error!r}")
            logger.error(traceback.format_exc().replace("\n", " | "))
            failures.append((trip_id, repr(error)))
    rows = [
        pd.read_json(p, typ="series")
        for p in sorted(out_dir.glob("*_stack.json"))
        if stack_done(out_dir, p.name.removesuffix("_stack.json"))
    ]
    if rows:
        index = pd.DataFrame(rows)
        write_csv_atomic(index, out_dir / "stacks_index.csv")
        logger.info(
            f"index: {len(index)} stacks, total {index['stack_MB'].sum() / 1000:.1f} GB, "
            f"median minutes {index['minutes'].median():.1f}"
        )
    logger.info(f"finished: failed={len(failures)}")
    for trip_id, message in failures:
        logger.error(f"failed: {trip_id}: {message}")
    return 1 if failures else 0


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--shard", type=str, default=None, help="K/N (0-based) for parallel jobs")
    args = parser.parse_args()
    sys.exit(main(args.config, args.limit, args.only, args.shard))

# %%
