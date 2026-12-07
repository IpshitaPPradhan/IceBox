"""Task 07: training chips (9-band 1024 x 1024 GeoTIFFs) from the whole-area stacks.

Usage: python 07_chips.py [config.json] [--only TRIPLET_ID] [--shard K/N]
For every stack of task 06: place non-overlapping fully valid squares (greedy, row by row,
128 px step), keep a square only if it has >= 400 good PM vectors in BOTH pairs and the
ice-chart rule holds on every pixel (SIC > 25 at all three dates; land and pixels without a
chart value fail). Kept chips hold 7 inputs + 2 targets.
"""

# %%
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from loguru import logger
from pyproj import Transformer
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from tqdm import tqdm

from icebox_step1 import chips
from icebox_step1.catalogue import write_csv_atomic
from icebox_step1.config import (
    REPO_ROOT,
    in_shard,
    load_config,
    parse_shard,
    run_dir,
    setup_logging,
)

TASK_NAME = "07_chips"
TASK_FOLDER = "07_chips"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
PIXEL_M = 100.0
LOOK_STEP = 8
LOOK_LIMITS_DB = (-18.88, -7.12)


# %%
def read_stack(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, rasterio.Affine, dict]:
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        wanted = [*chips.INPUT_BANDS, *chips.TARGET_BANDS, "valid_sar", "icechart_ok"]
        assert set(wanted) <= set(names), f"{path.name} lacks bands {set(wanted) - set(names)}"
        data = src.read([names.index(n) + 1 for n in wanted])
        assert src.crs.to_epsg() == 3413, f"{path.name} is not EPSG:3413"
        assert abs(src.transform.a - PIXEL_M) < 1e-6, f"{path.name} pixel is not 100 m"
        return data[:-2], data[-2] > 0, data[-1] > 0, src.transform, src.tags()


def write_chip(path: Path, layers: np.ndarray, transform: rasterio.Affine, tags: dict) -> None:
    names = [*chips.INPUT_BANDS, *chips.TARGET_BANDS]
    assert layers.shape[0] == len(names), f"expected {len(names)} bands, got {layers.shape[0]}"
    assert np.isfinite(layers).all(), f"non-finite values in chip {path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(
        part,
        "w",
        driver="GTiff",
        width=layers.shape[2],
        height=layers.shape[1],
        count=len(names),
        dtype="float32",
        crs="EPSG:3413",
        transform=transform,
        compress="deflate",
        predictor=3,
        tiled=True,
    ) as dst:
        dst.write(layers.astype("float32"))
        for index, name in enumerate(names, start=1):
            dst.set_band_description(index, name)
        dst.update_tags(
            inputs=",".join(chips.INPUT_BANDS), targets=",".join(chips.TARGET_BANDS), **tags
        )
    part.rename(path)


def look(path: Path, trip_id: str, hh: np.ndarray, valid: np.ndarray, table: pd.DataFrame) -> None:
    plt.switch_backend("Agg")
    step, chip = LOOK_STEP, chips.CHIP_PX
    small = hh[::step, ::step]
    fig, ax = plt.subplots(figsize=(6, 6 * hh.shape[0] / hh.shape[1] + 0.4))
    with np.errstate(divide="ignore", invalid="ignore"):
        ax.imshow(
            10 * np.log10(np.where(small > 0, small, np.nan)),
            cmap="gray",
            vmin=LOOK_LIMITS_DB[0],
            vmax=LOOK_LIMITS_DB[1],
        )
    ax.contour(valid[::step, ::step], levels=[0.5], colors="yellow", linewidths=0.8)
    for _, cand in table.dropna(subset=["row"]).iterrows():
        ax.add_patch(
            plt.Rectangle(
                (cand["col"] / step, cand["row"] / step),
                chip / step,
                chip / step,
                fill=False,
                lw=1.5,
                ec="lime" if cand["kept"] else "red",
            )
        )
    n_kept = int(table["kept"].sum())
    ax.set_title(
        f"{trip_id}: {n_kept} kept (green), {len(table) - n_kept} rejected (red)", fontsize=9
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def process_stack(trip_id: str, base: Path, out_dir: Path, min_vectors: int) -> pd.DataFrame:
    start = time.time()
    stack_dir = base / "06_stacks"
    layers, valid, ice_ok, transform, tags = read_stack(stack_dir / f"{trip_id}_stack.tif")
    pm = {}
    for kind in ("past", "future"):
        with np.load(stack_dir / "pm" / f"{trip_id}_{kind}_pm.npz") as data:
            pm[kind] = (data["pm_rows"], data["pm_cols"], data["keep"])
    to_lonlat = Transformer.from_crs("EPSG:3413", "EPSG:4326", always_xy=True)
    corners = chips.place_chips(valid)
    rows = []
    for number, (row, col) in enumerate(corners):
        n_past = chips.vectors_in_chip(*pm["past"], row, col)
        n_future = chips.vectors_in_chip(*pm["future"], row, col)
        ice_fraction = float(ice_ok[row : row + chips.CHIP_PX, col : col + chips.CHIP_PX].mean())
        reasons = chips.reject_reasons(n_past, n_future, ice_fraction, min_vectors)
        chip_id = f"{trip_id}_c{number:02d}"
        x = transform.c + (col + chips.CHIP_PX / 2) * PIXEL_M
        y = transform.f - (row + chips.CHIP_PX / 2) * PIXEL_M
        lon, lat = to_lonlat.transform(x, y)
        path = out_dir / "chips" / trip_id / f"{chip_id}.tif"
        if not reasons:
            window = Window(col, row, chips.CHIP_PX, chips.CHIP_PX)
            chip_tags = {**tags, "chip_id": chip_id, "stack_row": str(row), "stack_col": str(col)}
            write_chip(
                path,
                layers[:, row : row + chips.CHIP_PX, col : col + chips.CHIP_PX],
                window_transform(window, transform),
                chip_tags,
            )
        rows.append(
            {
                "trip_id": trip_id,
                "chip_id": chip_id,
                "row": row,
                "col": col,
                "centre_lon": round(lon, 3),
                "centre_lat": round(lat, 3),
                "vectors_past": n_past,
                "vectors_future": n_future,
                "icechart_ok_fraction": round(ice_fraction, 4),
                "kept": not reasons,
                "reject_reason": "; ".join(reasons),
                "file": "" if reasons else str(path),
            }
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "trip_id",
            "chip_id",
            "row",
            "col",
            "centre_lon",
            "centre_lat",
            "vectors_past",
            "vectors_future",
            "icechart_ok_fraction",
            "kept",
            "reject_reason",
            "file",
        ],
    )
    look_dir = out_dir / "looks"
    look_dir.mkdir(parents=True, exist_ok=True)
    look(look_dir / f"{trip_id}_chips.png", trip_id, layers[0], valid, table)
    write_csv_atomic(table, out_dir / "index" / f"{trip_id}_chips.csv")
    logger.info(
        f"{trip_id}: stack {valid.shape[1]}x{valid.shape[0]} px, candidates={len(table)}, "
        f"kept={int(table['kept'].sum())}, "
        f"rejected={json.dumps(summarise_reasons(table))}, {time.time() - start:.0f} s"
    )
    return table


def summarise_reasons(table: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for text in table["reject_reason"].fillna(""):
        for reason in filter(None, text.split("; ")):
            rule = " ".join(reason.split(" ")[:2])
            counts[rule] = counts.get(rule, 0) + 1
    return counts


def main(config_path: Path, only: str | None = None, shard_text: str | None = None) -> int:
    config = load_config(config_path)
    shard = parse_shard(shard_text)
    log_file = setup_logging(config, TASK_NAME, f"_shard{shard[0]}of{shard[1]}" if shard else "")
    assert config["chip_px"] == chips.CHIP_PX, "config chip_px differs from chips.CHIP_PX"
    assert config["chip_step_px"] == chips.CHIP_STEP_PX, "config chip_step_px differs"
    logger.info(
        f"task 07 start, config={config_path}, log={log_file}, only={only}, shard={shard_text}"
    )
    base = run_dir(config)
    out_dir = base / TASK_FOLDER
    (out_dir / "index").mkdir(parents=True, exist_ok=True)
    ids = sorted(
        p.name.removesuffix("_stack.json") for p in (base / "06_stacks").glob("*_stack.json")
    )
    no_tif = [i for i in ids if not (base / "06_stacks" / f"{i}_stack.tif").exists()]
    if no_tif:
        logger.warning(f"{len(no_tif)} stack JSONs without stack TIFF are skipped: {no_tif}")
    ids = [i for i in ids if i not in no_tif]
    todo = [
        i
        for position, i in enumerate(ids)
        if (only is None or i == only)
        and in_shard(position, shard)
        and not (out_dir / "index" / f"{i}_chips.csv").exists()
    ]
    logger.info(
        f"stacks={len(ids)}, to do={len(todo)}, min_vectors={config['min_vectors_per_chip']}"
    )
    failures = []
    for trip_id in tqdm(todo, desc="chips", mininterval=10):
        try:
            process_stack(trip_id, base, out_dir, config["min_vectors_per_chip"])
        except Exception as error:  # pylint: disable=broad-exception-caught
            logger.error(f"{trip_id}: FAILED: {error!r}")
            logger.error(traceback.format_exc().replace("\n", " | "))
            failures.append((trip_id, repr(error)))
    tables = [pd.read_csv(p) for p in sorted((out_dir / "index").glob("*_chips.csv"))]
    if tables:
        index = pd.concat(tables, ignore_index=True)
        write_csv_atomic(index, out_dir / "chips_index.csv")
        logger.info(
            f"index: {len(tables)} stacks, candidates={len(index)}, "
            f"kept={int(index['kept'].sum())}, "
            f"rejections by rule={json.dumps(summarise_reasons(index))}"
        )
    logger.info(f"finished: failed={len(failures)}")
    for trip_id, message in failures:
        logger.error(f"failed: {trip_id}: {message}")
    return 1 if failures else 0


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--shard", type=str, default=None, help="K/N (0-based) for parallel jobs")
    args = parser.parse_args()
    sys.exit(main(args.config, args.only, args.shard))

# %%
