"""Task 17: whole-scene drift forecast of one triplet, chip locator and choice of case chips."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from loguru import logger
from rasterio.windows import from_bounds

from icebox_unet.config import experiment_dir, load_config, setup_logging
from icebox_unet.data import INPUT_BANDS, PAST, TARGET_BANDS, WIND, preprocess
from icebox_unet.inference import TrainedModel
from icebox_unet.metrics import PooledMetrics, apply_wind_factor

plt.switch_backend("Agg")

TILE = 1024
OVERLAP = 256
LOOK = 8
USABLE_KM = 5.0
KM_DAY = 86.4
EXTRA_BANDS = ("valid_sar", "future_dist_to_vector_km")


def run_dir(chip_file: str) -> Path:
    """Stage 1 run folder of a chip file `<run>/07_chips/chips/<trip>/<chip>.tif`."""
    return Path(chip_file).parents[3]


def hh_db(hh: np.ndarray, bounds: list[float]) -> np.ndarray:
    """HH gamma0 (linear) to dB clipped to the display bounds; NaN where missing."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(10 * np.log10(np.where(hh > 0, hh, np.nan)), *bounds)


def read_stack(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, rasterio.Affine, dict]:
    """Inputs and targets (9, H, W), valid SAR mask, distance to vectors (km), transform, tags."""
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        wanted = [*INPUT_BANDS, *TARGET_BANDS, *EXTRA_BANDS]
        data = src.read([names.index(n) + 1 for n in wanted], out_dtype="float32")
        return data[:-2], data[-2] > 0, data[-1], src.transform, src.tags()


def pass_hh(
    name: str, search_dirs: list[Path], transform: rasterio.Affine, shape: tuple
) -> np.ndarray:
    """HH gamma0 (linear) of a SNAP pass on the stack grid; NaN when the pass is not found."""
    path = next((d / name for d in search_dirs if (d / name).is_file()), None)
    if path is None:
        logger.warning(f"pass {name} not found")
        return np.full(shape, np.nan, "float32")
    height, width = shape
    west, north = transform.c, transform.f
    east, south = west + width * transform.a, north + height * transform.e
    with rasterio.open(path) as src:
        window = (
            from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
        )
        hh = src.read(1, window=window, boundless=True, fill_value=0, out_dtype="float32")
    return hh[:height, :width]


def triplet_images(stack: Path, search_dirs: list[Path], hh_t: np.ndarray, transform, tags) -> list:
    """HH (linear) at t-1, t and t+1 on the stack grid."""
    passes = tags["passes"].split(";")
    before = pass_hh(passes[0], search_dirs, transform, hh_t.shape)
    after = pass_hh(passes[2], search_dirs, transform, hh_t.shape)
    return [before, hh_t, after]


def tile_starts(length: int) -> list[int]:
    """Window starts covering `length` with at least `OVERLAP` pixels of overlap."""
    if length <= TILE:
        return [0]
    starts = list(range(0, length - TILE, TILE - OVERLAP))
    return [*starts, length - TILE]


def taper() -> np.ndarray:
    """Blending weight of a window: 1 inside, falling linearly to near 0 over `OVERLAP` pixels."""
    ramp = np.minimum(1.0, (np.arange(TILE) + 0.5) / OVERLAP)
    side = np.minimum(ramp, ramp[::-1])
    return np.outer(side, side).astype("float32")


def forecast_scene(model: TrainedModel, x: np.ndarray) -> np.ndarray:
    """U-Net drift (2, H, W) over a whole stack from overlapping windows."""
    _, height, width = x.shape
    pad_h, pad_w = max(TILE - height, 0), max(TILE - width, 0)
    x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=np.nan)
    total = np.zeros((2, *x.shape[1:]), "float32")
    weight = np.zeros(x.shape[1:], "float32")
    w = taper()
    rows, cols = tile_starts(x.shape[1]), tile_starts(x.shape[2])
    for r in rows:
        for c in cols:
            part = (slice(r, r + TILE), slice(c, c + TILE))
            if np.isnan(x[0][part]).all():
                continue
            total[(slice(None), *part)] += model.predict(x[(slice(None), *part)]) * w
            weight[part] += w
    logger.info(f"{len(rows) * len(cols)} windows of {TILE} px")
    with np.errstate(invalid="ignore"):
        return (total / weight)[:, :height, :width]


def chip_index(chip_file: str, trip: str) -> pd.DataFrame:
    """Kept chips of a triplet with their stack row and column."""
    table = pd.read_csv(run_dir(chip_file) / "07_chips" / "index" / f"{trip}_chips.csv")
    return table[table["kept"]].reset_index(drop=True)


def draw_chips(ax: plt.Axes, chips: pd.DataFrame, highlight: str | None, numbers: bool) -> None:
    size = TILE / LOOK
    for _, chip in chips.iterrows():
        chosen = chip["chip_id"] == highlight
        ax.add_patch(
            plt.Rectangle(
                (chip["col"] / LOOK, chip["row"] / LOOK),
                size,
                size,
                fill=False,
                lw=2.4 if chosen else 1.0,
                ec="cyan" if chosen else "red",
                zorder=3 if chosen else 2,
            )
        )
        if numbers:
            ax.text(
                (chip["col"] + TILE / 2) / LOOK,
                (chip["row"] + TILE / 2) / LOOK,
                chip["chip_id"].rsplit("_c", 1)[1],
                color="cyan" if chosen else "red",
                ha="center",
                va="center",
                fontsize=8,
            )


def hh_panel(ax: plt.Axes, hh: np.ndarray, bounds: list[float], title: str):
    """Decimated HH (dB) panel."""
    small = hh_db(hh[::LOOK, ::LOOK], bounds)
    artist = ax.imshow(small, cmap="gray", vmin=bounds[0], vmax=bounds[1])
    ax.set_xlim(-0.5, small.shape[1] - 0.5)
    ax.set_ylim(small.shape[0] - 0.5, -0.5)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return artist


def speed_panel(ax: plt.Axes, drift: np.ndarray, mask: np.ndarray, vmax: float, title: str):
    """Decimated drift speed (km/day) with arrows, blank outside `mask`."""
    u, v = (np.where(mask, d, np.nan)[::LOOK, ::LOOK] * KM_DAY for d in drift)
    artist = ax.imshow(np.hypot(u, v), cmap="viridis", vmin=0, vmax=vmax)
    step = max(min(u.shape) // 14, 1)
    rows, cols = np.mgrid[step // 2 : u.shape[0] : step, step // 2 : u.shape[1] : step]
    ax.quiver(
        cols, rows, u[rows, cols], -v[rows, cols], color="white", scale=vmax * 18, width=0.004
    )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return artist


def figure_size(shape: tuple, columns: int, rows: int) -> tuple[float, float]:
    aspect = shape[0] / shape[1]
    return 4.2 * columns + 1.2, (4.2 * aspect + 0.5) * rows + 0.4


def cmd_pick(config: dict, exp: Path, args) -> None:
    """Chips of the split far from land, and the days with most of them."""
    chips = pd.read_csv(exp / "chips.csv", keep_default_na=False, dtype={"trip_id": str})
    chips = chips[chips["split"] == args.split]
    attrs = pd.concat(
        pd.read_csv(run_dir(f) / "07_chips" / "chip_attributes.csv")
        for f in chips.groupby("run")["file"].first()
    )
    table = chips.merge(attrs, on="chip_id", how="left")
    missing = int(table["dist_land_km"].isna().sum())
    assert missing < len(table), "no chip attributes found: run task 13 first"
    far = table[table["dist_land_km"] >= args.min_land_km]
    far = far.sort_values("n_vectors", ascending=False)
    cols = ["chip_id", "dist_land_km", "dist_open_water_km", "n_vectors"]
    days = (
        far.groupby("trip_id")
        .agg(chips_far=("chip_id", "size"), min_land_km=("dist_land_km", "min"))
        .join(table.groupby("trip_id").size().rename("chips_all"))
        .sort_values(["chips_far", "min_land_km"], ascending=False)
    )
    out = exp / "scenes"
    out.mkdir(exist_ok=True)
    far[cols].to_csv(out / f"chips_far_from_land_{args.split}.csv", index=False)
    days.to_csv(out / f"days_far_from_land_{args.split}.csv")
    logger.info(
        f"{len(far)} of {len(table)} {args.split} chips are at least {args.min_land_km} km from"
        f" land ({missing} without attributes)\nchips with most tracked vectors:\n"
        + far[cols].head(15).round(1).to_string(index=False)
        + "\ndays with most such chips:\n"
        + days.head(10).round(1).to_string()
    )


def cmd_locate(config: dict, exp: Path, args, search_dirs: list[Path]) -> None:
    """HH at t-1, t, t+1 over the stack with the common area and the chips of the triplet."""
    chips = pd.read_csv(exp / "chips.csv", keep_default_na=False, dtype={"trip_id": str})
    match = chips[chips["chip_id"] == args.chip]
    assert len(match), f"{args.chip} is not in chips.csv"
    chip = match.iloc[0]
    trip = chip["trip_id"]
    stack = run_dir(chip["file"]) / "06_stacks" / f"{trip}_stack.tif"
    with rasterio.open(stack) as src:
        names = list(src.descriptions)
        hh_t = src.read(names.index("sar_hh_gamma0") + 1, out_dtype="float32")
        valid = src.read(names.index("valid_sar") + 1) > 0
        transform, tags = src.transform, src.tags()
    images = triplet_images(stack, search_dirs, hh_t, transform, tags)
    index = chip_index(chip["file"], trip)
    bounds = config["sar_db_bounds"]["hh"]
    times = dict(item.split("=", 1) for item in tags["times"].split(", "))
    labels = [
        ("t-1", times.get("t_minus_24", "")),
        ("t", times.get("t", "")),
        ("t+1", times.get("t_plus_24", "")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=figure_size(hh_t.shape, 3, 1), constrained_layout=True)
    for k, (ax, image, (name, when)) in enumerate(zip(axes, images, labels, strict=True)):
        artist = hh_panel(ax, image, bounds, f"HH at {name}  {str(when)[:16]}")
        ax.contour(valid[::LOOK, ::LOOK], levels=[0.5], colors="yellow", linewidths=0.8)
        draw_chips(ax, index if k == 1 else index[index["chip_id"] == args.chip], args.chip, k == 1)
    fig.colorbar(artist, ax=axes, shrink=0.7, label="HH backscatter (dB)")
    fig.suptitle(
        f"Triplet {trip} ({chip['split']}): common area (yellow), chips (red), {args.chip} (cyan)",
        fontsize=10,
    )
    out = exp / "scenes"
    out.mkdir(exist_ok=True)
    path = out / f"locate_{args.chip}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    logger.info(f"wrote {path}")


def write_forecast(path: Path, drift: np.ndarray, transform, tags: dict) -> None:
    """U-Net drift of the scene as a 2-band GeoTIFF (m/s, u along columns, v down the rows)."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=drift.shape[2],
        height=drift.shape[1],
        count=2,
        dtype="float32",
        crs="EPSG:3413",
        transform=transform,
        compress="deflate",
        predictor=3,
        tiled=True,
        nodata=np.nan,
    ) as dst:
        dst.write(drift.astype("float32"))
        dst.set_band_description(1, "unet_drift_u_m_s")
        dst.set_band_description(2, "unet_drift_v_m_s")
        dst.update_tags(times=tags.get("times", ""), passes=tags.get("passes", ""))
    logger.info(f"wrote {path}")


def cmd_scene(config: dict, exp: Path, args, search_dirs: list[Path]) -> None:
    """Whole-stack forecast, scores and figure for one triplet."""
    chips = pd.read_csv(exp / "chips.csv", keep_default_na=False, dtype={"trip_id": str})
    match = chips[chips["trip_id"] == args.trip]
    assert len(match), f"no chips of {args.trip} in chips.csv"
    first = match.iloc[0]
    split = first["split"] or "gap day"
    if split != "test":
        logger.warning(f"{args.trip} is a {split} day: the model may have seen it")
    stack = run_dir(first["file"]) / "06_stacks" / f"{args.trip}_stack.tif"
    layers, valid, dist, transform, tags = read_stack(stack)
    bounds = config["sar_db_bounds"]
    x, y = preprocess(layers, bounds)
    model = TrainedModel(exp, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    unet = forecast_scene(model, x)
    wind = apply_wind_factor(x[list(WIND)], model.wind_factor)
    persistence = x[list(PAST)]

    usable = valid & (dist <= USABLE_KM) & np.isfinite(y).all(axis=0)
    truth = np.where(usable, y, np.nan)
    scores = {}
    for name, field in (("unet", unet), ("wind", wind), ("persistence", persistence)):
        scores[name] = PooledMetrics()
        scores[name].add(np.where(valid, field, np.nan), truth)
    table = pd.DataFrame({n: m.result(scores["persistence"]) for n, m in scores.items()}).T
    out = exp / "scenes"
    out.mkdir(exist_ok=True)
    table.to_csv(out / f"scene_{args.trip}_scores.csv")
    logger.info(
        f"{args.trip} ({split}), {int(usable.sum())} usable pixels:\n{table.round(4).to_string()}"
    )
    write_forecast(
        out / f"scene_{args.trip}_unet.tif", np.where(valid, unet, np.nan), transform, tags
    )

    images = triplet_images(stack, search_dirs, layers[0], transform, tags)
    index = chip_index(first["file"], args.trip)
    vmax = float(np.nanpercentile(np.hypot(*truth) * KM_DAY, 99)) if usable.any() else 30.0
    times = dict(item.split("=", 1) for item in tags["times"].split(", "))
    fig, axes = plt.subplots(2, 3, figsize=figure_size(valid.shape, 3, 2), constrained_layout=True)
    for ax, image, name, key in zip(
        axes[0], images, ("t-1", "t", "t+1"), ("t_minus_24", "t", "t_plus_24"), strict=True
    ):
        sar = hh_panel(ax, image, bounds["hh"], f"HH at {name}  {times.get(key, '')[:16]}")
        ax.contour(valid[::LOOK, ::LOOK], levels=[0.5], colors="yellow", linewidths=0.8)
    draw_chips(axes[0, 1], index, None, True)

    def label(name: str) -> str:
        row = table.loc[name]
        return (
            f"RMSE {row['rmse_vec'] * KM_DAY:.2f} km/day, skill {row['skill_vs_persistence']:.3f}"
        )

    panels = (
        (y, usable, f"Retrieved drift t -> t+1 (within {USABLE_KM:.0f} km of vectors)"),
        (wind, valid, f"Wind baseline: {label('wind')}"),
        (unet, valid, f"U-Net forecast: {label('unet')}"),
    )
    for ax, (field, mask, title) in zip(axes[1], panels, strict=True):
        speed = speed_panel(ax, field, mask, vmax, title)
    fig.colorbar(sar, ax=axes[0], shrink=0.7, label="HH backscatter (dB)")
    fig.colorbar(speed, ax=axes[1], shrink=0.7, label="drift speed (km/day)")
    fig.suptitle(
        f"Triplet {args.trip} ({split}): forecast for t+1 over the whole scene", fontsize=10
    )
    path = out / f"scene_{args.trip}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    logger.info(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("command", choices=("pick", "locate", "scene"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--min-land-km", type=float, default=100.0)
    parser.add_argument("--chip")
    parser.add_argument("--trip")
    parser.add_argument("--stage1-config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config, f"17_scene_{args.command}")
    exp = experiment_dir(config)
    if args.command == "pick":
        cmd_pick(config, exp, args)
        return
    search_dirs = []
    if args.stage1_config:
        from icebox_step1.config import load_config as load_stage1_config
        from icebox_step1.config import pass_search_dirs

        search_dirs = pass_search_dirs(load_stage1_config(args.stage1_config))
    if args.command == "locate":
        assert args.chip, "give --chip"
        cmd_locate(config, exp, args, search_dirs)
    else:
        assert args.trip, "give --trip"
        cmd_scene(config, exp, args, search_dirs)


if __name__ == "__main__":
    main()
