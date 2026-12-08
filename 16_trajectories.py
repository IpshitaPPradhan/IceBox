"""Task 16: position error of 1- to 3-day drift forecasts against LIMoSAT ice trajectories."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import rasterio
import torch
import torch.nn.functional as F
from loguru import logger
from rasterio.transform import array_bounds
from rasterio.windows import from_bounds
from tqdm import tqdm

from icebox_unet.advect import advect_points, moved_image, pixel_to_xy, xy_to_pixel
from icebox_unet.config import experiment_dir, load_config, setup_logging
from icebox_unet.data import PAST, WIND, preprocess, read_chip
from icebox_unet.inference import TrainedModel
from icebox_unet.metrics import apply_wind_factor

plt.switch_backend("Agg")

DAY_S = 86400.0
LEADS = (1, 2, 3)
START_TOL = pd.Timedelta(hours=3)
MAX_GAP = pd.Timedelta(hours=30)
SAR = (0, 1)
METHODS = ("unet", "persistence", "wind", "no motion")
LABELS = {
    "unet": "U-Net",
    "persistence": "Persistence",
    "wind": "Wind baseline",
    "no motion": "No motion",
    "retrieved": "Retrieved drift (day 1)",
}
SEASONS = {
    "Winter (Jan-Mar)": (1, 2, 3),
    "Spring (Apr-Jun)": (4, 5, 6),
    "Autumn (Sep-Dec)": (9, 10, 11, 12),
}
CASE_FEATURES = 80
COLUMNS = ["trajectory_id", "time", "x_m", "y_m", "interpolated", "quality_flags"]


def period_file(folder: Path, when: pd.Timestamp) -> Path:
    """LIMoSAT file whose primary window (1 August to 1 August) holds `when`."""
    year = when.year if when.month >= 8 else when.year - 1
    return folder / f"limosat_{year}05_{year + 1}07.parquet"


def read_observations(
    path: Path, start: pd.Timestamp, end: pd.Timestamp, box: tuple
) -> pd.DataFrame:
    """LIMoSAT rows of one file between two times (naive UTC) inside an EPSG:3413 box."""
    stamp = pa.timestamp("ms", tz="UTC")
    x0, y0, x1, y1 = box
    condition = (
        (ds.field("time") >= pa.scalar(start.tz_localize("UTC"), type=stamp))
        & (ds.field("time") <= pa.scalar(end.tz_localize("UTC"), type=stamp))
        & (ds.field("x_m") >= x0)
        & (ds.field("x_m") <= x1)
        & (ds.field("y_m") >= y0)
        & (ds.field("y_m") <= y1)
    )
    table = (
        ds.dataset(path, format="parquet").to_table(columns=COLUMNS, filter=condition).to_pandas()
    )
    table["time"] = table["time"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
    return table.sort_values("time").reset_index(drop=True)


def positions_at(tracks: pd.DataFrame, keys: np.ndarray, when: pd.Timestamp) -> pd.DataFrame:
    """Position of each trajectory at `when`, linear between its neighbouring observations.

    Invalid (NaN) when an observation is missing on either side, the two are more than
    `MAX_GAP` apart, or the displacement arriving at the later one is interpolated or flagged.
    """
    target = pd.DataFrame(
        {"trajectory_id": keys, "time": np.full(len(keys), when.to_datetime64(), "datetime64[ns]")}
    )
    kw = {"on": "time", "by": "trajectory_id"}
    before = pd.merge_asof(target, tracks, direction="backward", **kw)
    after = pd.merge_asof(target, tracks, direction="forward", **kw)
    span = (after["t_obs"] - before["t_obs"]).dt.total_seconds()
    weight = np.where(
        span > 0, (when - before["t_obs"]).dt.total_seconds() / span.replace(0, np.nan), 0.0
    )
    x = before["x_m"] + weight * (after["x_m"] - before["x_m"])
    y = before["y_m"] + weight * (after["y_m"] - before["y_m"])
    direct = after["interpolated"].eq(False) & after["quality_flags"].eq(0)
    ok = (
        before["t_obs"].notna()
        & after["t_obs"].notna()
        & (span <= MAX_GAP.total_seconds())
        & ((span == 0) | direct)
    )
    return pd.DataFrame(
        {"trajectory_id": keys, "x": np.where(ok, x, np.nan), "y": np.where(ok, y, np.nan)}
    )


def wind_days(exp: Path, chip_id: str, shape: tuple[int, int]) -> list[np.ndarray] | None:
    """Daily wind fields (2, H, W) for days 1-3 from task 15, upsampled to the chip grid."""
    path = exp / "wind_days" / f"{chip_id}.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        coarse = torch.from_numpy(np.stack([data["u"], data["v"]], axis=1).astype("float32"))
    fine = F.interpolate(coarse, size=shape, mode="bilinear", align_corners=False).numpy()
    return [fine[k] for k in range(fine.shape[0])]


def rollout(model: TrainedModel, x: np.ndarray, winds: list[np.ndarray]) -> tuple[list, list]:
    """Three daily U-Net forecasts and the inputs used for each day."""
    drifts, inputs = [], []
    current = x.copy()
    for k in range(len(LEADS)):
        if k > 0:
            previous = drifts[-1]
            moved = current.copy()
            for band in SAR:
                moved[band] = moved_image(current[band], previous, DAY_S)
            moved[list(PAST)] = previous
            moved[list(WIND)] = winds[k]
            current = moved
        inputs.append(current)
        drifts.append(model.predict(current))
    return drifts, inputs


def chip_errors(chip: pd.Series, ctx: dict, obs: pd.DataFrame) -> tuple[list[dict], dict]:
    """Position errors (km) of every method for the LIMoSAT features that start in the chip."""
    t0, transform = ctx["t0"], ctx["transform"]
    height, width = ctx["x"].shape[1:]
    near = obs[(obs["time"] - t0).abs() <= START_TOL]
    rows, cols = xy_to_pixel(transform, near["x_m"].to_numpy(), near["y_m"].to_numpy())
    inside = (rows >= 0) & (rows <= height - 1) & (cols >= 0) & (cols <= width - 1)
    keys = np.unique(near.loc[inside, "trajectory_id"].to_numpy())
    if not len(keys):
        return [], {}
    tracks = obs[obs["trajectory_id"].isin(keys)].assign(t_obs=lambda d: d["time"])
    truth = [positions_at(tracks, keys, t0 + pd.Timedelta(days=k)) for k in (0, *LEADS)]
    start = truth[0]
    r0, c0 = xy_to_pixel(transform, start["x"].to_numpy(), start["y"].to_numpy())
    paths = {
        name: advect_points(r0, c0, fields, DAY_S) for name, fields in ctx["forecasts"].items()
    }
    paths["no motion"] = [(r0, c0)] * len(LEADS)
    results = []
    for k, lead in enumerate(LEADS):
        tx, ty = truth[lead]["x"].to_numpy(), truth[lead]["y"].to_numpy()
        common = np.isfinite(tx) & np.isfinite(r0)
        for name in METHODS:
            common &= np.isfinite(paths[name][k][0])
        if lead == 1:
            common_ret = common & np.isfinite(paths["retrieved"][0][0])
        for name in (*METHODS, "retrieved") if lead == 1 else METHODS:
            use = common_ret if name == "retrieved" else common
            if not use.any():
                continue
            px, py = pixel_to_xy(transform, *paths[name][k])
            error = np.hypot(px[use] - tx[use], py[use] - ty[use]) / 1000
            results.append(
                {
                    "chip_id": chip["chip_id"],
                    "month": int(chip["month"][5:7]),
                    "lead": lead,
                    "method": name,
                    "n": int(use.sum()),
                    "error_km": float(error.mean()),
                }
            )
    case = {"keys": keys, "truth": truth, "paths": paths, "start": (r0, c0)}
    return results, case


def summarise(per_chip: pd.DataFrame) -> pd.DataFrame:
    """Feature-weighted mean error per method and lead, overall and by season."""
    rows = []
    groups = {
        "All": per_chip,
        **{s: per_chip[per_chip["month"].isin(m)] for s, m in SEASONS.items()},
    }
    for group, table in groups.items():
        for (method, lead), part in table.groupby(["method", "lead"]):
            rows.append(
                {
                    "group": group,
                    "method": method,
                    "lead": lead,
                    "chips": len(part),
                    "features": int(part["n"].sum()),
                    "error_km": float(np.average(part["error_km"], weights=part["n"])),
                }
            )
    return pd.DataFrame(rows)


def figure_lead_time(summary: pd.DataFrame, path: Path) -> None:
    """Mean position error against lead time, one panel per group, one line per method."""
    groups = [g for g in ("All", *SEASONS) if g in set(summary["group"])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True, squeeze=False)
    colours = {"unet": "C0", "persistence": "C1", "wind": "C2", "no motion": "C7", "retrieved": "k"}
    for ax, group in zip(axes.ravel(), groups, strict=False):
        part = summary[summary["group"] == group]
        for method in (*METHODS, "retrieved"):
            line = part[part["method"] == method].sort_values("lead")
            if line.empty:
                continue
            style = {
                "marker": "*" if method == "retrieved" else "o",
                "ms": 10 if method == "retrieved" else 5,
            }
            ax.plot(
                line["lead"], line["error_km"], color=colours[method], label=LABELS[method], **style
            )
        chips = part["chips"].max() if len(part) else 0
        ax.set_title(f"{group} ({chips} chips)", fontsize=10)
        ax.set_xticks(LEADS, [f"{k}-day" for k in LEADS])
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(groups) :]:
        ax.set_axis_off()
    fig.supylabel("Ice position error (km)")
    fig.supxlabel("Lead time")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=9)
    fig.suptitle("Mean position error of LIMoSAT ice features")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {path}")


def figure_case(ctx: dict, case: dict, sar: dict, bounds: tuple, path: Path) -> None:
    """SAR at t-1, t, t+1 (real, if given) and the forecast images for t+1..t+3 with features."""
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.6), constrained_layout=True)
    real = [("t-1", sar.get("t-1")), ("t", ctx["x"][0]), ("t+1", sar.get("t+1"))]
    for ax, (name, image) in zip(axes[0], real, strict=True):
        if image is not None:
            image_artist = ax.imshow(image, cmap="gray", vmin=bounds[0], vmax=bounds[1])
        ax.set_title(
            f"SAR at {name}" + ("" if image is not None else " (not available)"), fontsize=9
        )
    for k, ax in enumerate(axes[1]):
        ax.imshow(
            ctx["inputs"][k + 1][0] if k + 1 < len(ctx["inputs"]) else ctx["moved_day3"],
            cmap="gray",
            vmin=bounds[0],
            vmax=bounds[1],
        )
        truth = case["truth"][k + 1]
        tr, tc = xy_to_pixel(ctx["transform"], truth["x"].to_numpy(), truth["y"].to_numpy())
        pr, pc = case["paths"]["unet"][k]
        height, width = ctx["x"].shape[1:]
        inside = (tr >= 0) & (tr <= height - 1) & (tc >= 0) & (tc <= width - 1)
        both = np.flatnonzero(inside & np.isfinite(pr))
        both = both[:: max(len(both) // CASE_FEATURES, 1)]
        ax.plot(
            np.stack([pc[both], tc[both]]), np.stack([pr[both], tr[both]]), color="gold", lw=0.8
        )
        ax.plot(tc[both], tr[both], "o", ms=3, mfc="none", mec="gold", label="LIMoSAT position")
        ax.plot(pc[both], pr[both], "+", ms=5, color="red", label="U-Net forecast")
        ax.set_title(f"Forecast for t+{k + 1} (U-Net, SAR moved), {len(both)} features", fontsize=9)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    axes[1, 0].legend(handles[-2:], labels[-2:], fontsize=7, loc="lower left")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, ctx["x"].shape[2] - 0.5)
        ax.set_ylim(ctx["x"].shape[1] - 0.5, -0.5)
    fig.colorbar(image_artist, ax=axes, shrink=0.6, label="HH backscatter (dB)")
    fig.suptitle(f"{ctx['id']}: t = {ctx['t0']:%Y-%m-%d %H:%M}", fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {path}")


def stack_tags(chip: pd.Series) -> tuple[pd.Timestamp, list[str]]:
    """Time of the SAR image at t and the passes of the chip's stack."""
    stack = Path(chip["file"]).parents[3] / "06_stacks" / f"{chip['trip_id']}_stack.tif"
    if not stack.is_file():
        return chip["t0"], []
    with rasterio.open(stack) as src:
        tags = src.tags()
    times = dict(item.split("=", 1) for item in tags["times"].split(", "))
    t0 = pd.Timestamp(times["t"])
    t0 = t0.tz_convert("UTC").tz_localize(None) if t0.tzinfo else t0
    return t0, tags["passes"].split(";")


def real_sar(ctx: dict, search_dirs: list[Path]) -> dict:
    """HH (dB) of the t-24 h and t+24 h passes on the chip grid, where the passes are found."""
    out = {}
    height, width = ctx["x"].shape[1:]
    west, south, east, north = array_bounds(height, width, ctx["transform"])
    if len(ctx["passes"]) < 3:
        return out
    for name, index in (("t-1", 0), ("t+1", 2)):
        path = next(
            (d / ctx["passes"][index] for d in search_dirs if (d / ctx["passes"][index]).is_file()),
            None,
        )
        if path is None:
            continue
        with rasterio.open(path) as src:
            window = (
                from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
            )
            hh = src.read(1, window=window, boundless=True, fill_value=0, out_dtype="float32")
        hh = hh[:height, :width]
        out[name] = np.where(hh > 0, 10 * np.log10(np.maximum(hh, 1e-6)), np.nan)
    return out


def main() -> None:
    """Roll out, match LIMoSAT features, summarise and plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--limosat", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--case", default=None)
    parser.add_argument("--stage1-config", type=Path, default=None)
    parser.add_argument("--max-chips", type=int, default=int(os.environ.get("MAX_CHIPS", 0)))
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config, "16_trajectories")
    exp = experiment_dir(config)
    out = exp / f"trajectories_{args.split}"
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrainedModel(exp, device)
    bounds = config["sar_db_bounds"]
    search_dirs = []
    if args.stage1_config:
        from icebox_step1.config import load_config as load_stage1_config
        from icebox_step1.config import pass_search_dirs

        search_dirs = pass_search_dirs(load_stage1_config(args.stage1_config))

    chips = pd.read_csv(exp / "chips.csv", keep_default_na=False, dtype={"trip_id": str})
    chips = chips[chips["split"] == args.split].sort_values("trip_id").reset_index(drop=True)
    if args.case:
        chips = chips[chips["chip_id"] == args.case]
        assert len(chips), f"{args.case} is not a {args.split} chip"
    elif args.max_chips:
        chips = chips.iloc[np.linspace(0, len(chips) - 1, args.max_chips).astype(int)]
    chips["t0"] = pd.to_datetime(chips["trip_id"], format="%Y%m%dT%H%M")
    logger.info(f"{len(chips)} chips in {args.split}; wind factor {model.wind_factor}")

    results, skipped = [], {"no wind days": 0, "no LIMoSAT file": 0, "no features": 0}
    for _, group in chips.groupby(chips["t0"].dt.to_period("M")):
        files = {period_file(args.limosat, t) for t in group["t0"]}
        boxes = []
        for _, chip in group.iterrows():
            with rasterio.open(chip["file"]) as src:
                boxes.append(tuple(src.bounds))
        margin = 150_000
        box = (
            min(b[0] for b in boxes) - margin,
            min(b[1] for b in boxes) - margin,
            max(b[2] for b in boxes) + margin,
            max(b[3] for b in boxes) + margin,
        )
        start, end = (
            group["t0"].min() - START_TOL,
            group["t0"].max() + pd.Timedelta(days=3) + MAX_GAP,
        )
        obs_by_file = {f: read_observations(f, start, end, box) for f in files if f.is_file()}
        for _, chip in tqdm(
            group.iterrows(), total=len(group), desc=f"{group['t0'].iloc[0]:%Y-%m}", mininterval=30
        ):
            source = period_file(args.limosat, chip["t0"])
            if source not in obs_by_file:
                skipped["no LIMoSAT file"] += 1
                continue
            x, y = preprocess(read_chip(Path(chip["file"])), bounds)
            winds = wind_days(exp, chip["chip_id"], x.shape[1:])
            if winds is None:
                skipped["no wind days"] += 1
                continue
            winds[0] = x[list(WIND)]
            drifts, inputs = rollout(model, x, winds)
            with rasterio.open(chip["file"]) as src:
                transform = src.transform
            t0, passes = stack_tags(chip)
            ctx = {
                "id": chip["chip_id"],
                "t0": t0,
                "passes": passes,
                "transform": transform,
                "x": x,
                "inputs": inputs,
                "forecasts": {
                    "unet": drifts,
                    "persistence": [x[list(PAST)]] * len(LEADS),
                    "wind": [apply_wind_factor(w, model.wind_factor) for w in winds],
                    "retrieved": [y],
                },
            }
            ctx["moved_day3"] = moved_image(inputs[-1][0], drifts[-1], DAY_S)
            rows, case = chip_errors(chip, ctx, obs_by_file[source])
            if not rows:
                skipped["no features"] += 1
                continue
            results += rows
            if args.case == chip["chip_id"]:
                sar = real_sar(ctx, search_dirs) if search_dirs else {}
                figure_case(ctx, case, sar, bounds["hh"], out / f"case_{chip['chip_id']}.png")

    if args.case:
        logger.info(
            f"case figure only for {args.case}; tables and lead-time figure left as they were"
        )
        return
    per_chip = pd.DataFrame(results)
    assert len(per_chip), f"no chip could be scored: {skipped}"
    per_chip.to_csv(out / "per_chip.csv", index=False)
    summary = summarise(per_chip)
    summary.to_csv(out / "summary.csv", index=False)
    table = summary[summary["group"] == "All"].pivot(
        index="method", columns="lead", values="error_km"
    )
    logger.info(f"skipped chips: {skipped}")
    logger.info(
        "mean position error (km) of LIMoSAT features, all chips:\n" + table.round(2).to_string()
    )
    figure_lead_time(summary, out / "lead_time_error.png")


if __name__ == "__main__":
    main()
