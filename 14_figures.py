"""Task 14: figures of drift retrieval, buoy validation, model comparison and a prediction case."""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from loguru import logger
from matplotlib.colors import SymLogNorm
from rasterio.transform import array_bounds, xy
from rasterio.warp import transform as warp_coords
from rasterio.windows import from_bounds

from icebox_step1.config import load_config as load_stage1_config
from icebox_step1.config import pass_search_dirs
from icebox_unet.advect import moved_image
from icebox_unet.config import experiment_dir, load_config, resolve_path, setup_logging
from icebox_unet.data import (
    WIND,
    preprocess,
    read_chip,
    vector_file,
)
from icebox_unet.inference import TrainedModel
from icebox_unet.metrics import apply_wind_factor

plt.switch_backend("Agg")

PIXEL_M = 100.0
KM_PER_DAY = 86.4
STRIDE = 8
DEFAULT_STRIDE = STRIDE
ARROW_STEP = 64
DPI = 150
HH = 0


def naive_utc(value: str) -> pd.Timestamp:
    """Timestamp in UTC without a time zone, so stack and buoy times compare."""
    stamp = pd.Timestamp(value)
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo else stamp


def find_chip(out: Path, chip: str) -> pd.Series:
    """Row of `chips.csv` for a chip id, or the most deformed test chip for `auto`."""
    chips = pd.read_csv(out / "chips.csv", keep_default_na=False, dtype={"trip_id": str})
    if chip == "auto":
        compare = pd.read_csv(out / "eval_test" / "chip_compare.csv")
        assert "deformation" in compare, "rerun task 12 to get chip deformation, or give --chip"
        chip = compare.sort_values("deformation", ascending=False)["chip_id"].iloc[0]
        logger.info(f"chip with the strongest reference deformation: {chip}")
    match = chips[chips["chip_id"] == chip]
    assert len(match) == 1, f"chip {chip} not in {out / 'chips.csv'}"
    return match.iloc[0]


def chip_context(row: pd.Series, bounds: dict) -> dict:
    """Physical inputs and reference of a chip, its grid, and the times and passes of its stack."""
    path = Path(row["file"])
    x, y = preprocess(read_chip(path), bounds)
    with rasterio.open(path) as src:
        transform, crs = src.transform, src.crs
    run_dir = path.parents[3]
    with rasterio.open(run_dir / "06_stacks" / f"{row['trip_id']}_stack.tif") as src:
        tags = src.tags()
    times = dict(item.split("=", 1) for item in tags["times"].split(", "))
    return {
        "id": row["chip_id"],
        "path": path,
        "x": x,
        "y": y,
        "transform": transform,
        "crs": crs,
        "t0": naive_utc(times["t"]),
        "t1": naive_utc(times["t_plus_24"]),
        "passes": tags["passes"].split(";"),
    }


def future_hh_db(ctx: dict, search_dirs: list[Path]) -> np.ndarray:
    """HH backscatter (dB) of the t+24 h pass on the chip grid."""
    name = ctx["passes"][2]
    path = next((d / name for d in search_dirs if (d / name).is_file()), None)
    assert path is not None, f"pass {name} not found in {search_dirs}"
    height, width = ctx["x"].shape[1:]
    west, south, east, north = array_bounds(height, width, ctx["transform"])
    with rasterio.open(path) as src:
        window = (
            from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
        )
        hh = src.read(1, window=window, boundless=True, fill_value=0, out_dtype="float32")
    hh = hh[:height, :width]
    return np.where(hh > 0, 10 * np.log10(np.maximum(hh, 1e-6)), np.nan)


def block_mean(field: np.ndarray, size: int) -> np.ndarray:
    """Mean over `size` x `size` pixel blocks, ignoring NaN; partial blocks at the edges are cut."""
    height, width = (n // size * size for n in field.shape)
    blocks = field[:height, :width].reshape(height // size, size, width // size, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


def deformation(drift: np.ndarray, stride: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Divergence and maximum shear (1/day) of the drift averaged over `stride`-pixel blocks."""
    stride = stride or STRIDE
    u, v = block_mean(drift[0], stride), block_mean(drift[1], stride)
    du_dy, du_dx = np.gradient(u, stride * PIXEL_M)
    dv_dy, dv_dx = np.gradient(v, stride * PIXEL_M)
    div = (du_dx + dv_dy) * 86400
    shear = np.sqrt((du_dx - dv_dy) ** 2 + (du_dy + dv_dx) ** 2) * 86400
    return div, shear


def scale_tag() -> str:
    """File name suffix for a deformation scale other than the default."""
    return "" if STRIDE == DEFAULT_STRIDE else f"_{STRIDE * PIXEL_M / 1000:g}km"


def latlon_lines(ax: plt.Axes, ctx: dict) -> None:
    """Latitude and longitude lines over a chip panel drawn in pixel coordinates."""
    height, width = ctx["x"].shape[1:]
    step = max(min(height, width) // 16, 1)
    rows, cols = np.mgrid[0:height:step, 0:width:step]
    xs, ys = xy(ctx["transform"], rows.ravel(), cols.ravel())
    lon, lat = (np.reshape(a, rows.shape) for a in warp_coords(ctx["crs"], "EPSG:4326", xs, ys))
    for values, fmt, spacing in ((lat, "%.1f°N", 0.2), (lon, "%.0f°E", 2.0)):
        levels = np.arange(
            np.floor(values.min() / spacing) * spacing, values.max() + spacing, spacing
        )
        lines = ax.contour(cols, rows, values, levels=levels, colors="w", linewidths=0.5, alpha=0.7)
        ax.clabel(lines, fmt=fmt, fontsize=6)


def chip_axes(ax: plt.Axes, ctx: dict, title: str) -> None:
    """Common look of a chip panel."""
    latlon_lines(ax, ctx)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def show_sar(ax: plt.Axes, image: np.ndarray, bounds: tuple[float, float]):
    """Grey-scale backscatter."""
    return ax.imshow(image, cmap="gray", vmin=bounds[0], vmax=bounds[1], interpolation="nearest")


def show_deformation(ax: plt.Axes, values: np.ndarray, kind: str, limit: float, log: bool = False):
    """Divergence (diverging colours) or shear (sequential) on the chip extent."""
    height = values.shape[0] * STRIDE
    extent = (-0.5, values.shape[1] * STRIDE - 0.5, height - 0.5, -0.5)
    if kind == "div":
        norm = SymLogNorm(linthresh=0.1, vmin=-limit, vmax=limit) if log else None
        return ax.imshow(
            values,
            cmap="RdBu_r",
            vmin=None if log else -limit,
            vmax=None if log else limit,
            norm=norm,
            extent=extent,
            interpolation="nearest",
        )
    return ax.imshow(
        values, cmap="magma", vmin=0, vmax=limit, extent=extent, interpolation="nearest"
    )


def show_speed(ax: plt.Axes, drift: np.ndarray, vmax: float):
    """Speed (km/day) with direction arrows every `ARROW_STEP` pixels."""
    image = ax.imshow(
        np.hypot(*drift) * KM_PER_DAY, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest"
    )
    rows, cols = np.mgrid[
        ARROW_STEP // 2 : drift.shape[1] : ARROW_STEP, ARROW_STEP // 2 : drift.shape[2] : ARROW_STEP
    ]
    ax.quiver(
        cols, rows, drift[0][rows, cols], drift[1][rows, cols], color="w", angles="xy", width=0.004
    )
    return image


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {path}")


def sar_limits(config: dict) -> tuple[float, float]:
    """HH colour limits from the clipping bounds of the configuration."""
    low, high = config["sar_db_bounds"]["hh"]
    return low, high


def figure_retrieval(config: dict, ctx: dict, future_hh: np.ndarray, out: Path) -> None:
    """SAR at t and t+24 h, tracked vectors, moved image, divergence and shear of the reference."""
    dt_s = (ctx["t1"] - ctx["t0"]).total_seconds()
    hh0 = ctx["x"][HH]
    limits = sar_limits(config)
    div, shear = deformation(ctx["y"])
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4), constrained_layout=True)
    show_sar(axes[0, 0], hh0, limits)
    chip_axes(axes[0, 0], ctx, f"(a) $t_0$ {ctx['t0']:%Y-%m-%d %H:%M}")
    image = show_sar(axes[0, 1], future_hh, limits)
    chip_axes(axes[0, 1], ctx, f"(b) $t_1$ {ctx['t1']:%Y-%m-%d %H:%M}")
    show_sar(axes[0, 2], moved_image(hh0, ctx["y"], dt_s), limits)
    chip_axes(axes[0, 2], ctx, r"(c) $t_0$ moved by the retrieved drift")
    fig.colorbar(image, ax=axes[0, :], shrink=0.8, label="HH backscatter (dB)")
    show_sar(axes[1, 0], hh0, limits)
    vectors = vector_file(ctx["path"])
    if vectors.is_file():
        with np.load(vectors) as data:
            pick = slice(None, None, max(len(data["rows"]) // 150, 1))
            r, c = data["rows"][pick], data["cols"][pick]
            axes[1, 0].quiver(
                c,
                r,
                data["u"][pick] * dt_s / PIXEL_M,
                data["v"][pick] * dt_s / PIXEL_M,
                color="gold",
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.004,
            )
    chip_axes(axes[1, 0], ctx, r"(d) tracked displacement $\Delta x_{t_0 \to t_1}$")
    limit = float(np.nanpercentile(np.abs(div), 99)) or 0.1
    image = show_deformation(axes[1, 1], div, "div", limit)
    chip_axes(axes[1, 1], ctx, r"(e) divergence $\nabla \cdot u$")
    fig.colorbar(image, ax=axes[1, 1], shrink=0.8, label="divergence (1/day)")
    image = show_deformation(axes[1, 2], shear, "shear", float(np.nanpercentile(shear, 99)) or 0.1)
    chip_axes(axes[1, 2], ctx, "(f) shear")
    fig.colorbar(image, ax=axes[1, 2], shrink=0.8, label="shear (1/day)")
    save(fig, out / f"retrieval_{ctx['id']}{scale_tag()}.png")


def figure_models(
    config: dict, ctx: dict, experiments: list[Path], labels: list[str], out: Path
) -> None:
    """Divergence of the reference and of each model's forecast on one chip (symmetric log)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fields = [
        (label, deformation(TrainedModel(exp, device).predict(ctx["x"]))[0])
        for exp, label in zip(experiments, labels, strict=True)
    ]
    target_div = deformation(ctx["y"])[0]
    limit = max(float(np.nanpercentile(np.abs(target_div), 99.5)), 0.2)
    columns = 1 + (len(fields) + 1) // 2
    fig, axes = plt.subplots(
        2, columns, figsize=(3.4 * columns + 1, 7), constrained_layout=True, squeeze=False
    )
    image = show_deformation(axes[0, 0], target_div, "div", limit, log=True)
    chip_axes(axes[0, 0], ctx, "(a) Reference")
    show_sar(axes[1, 0], ctx["x"][HH], sar_limits(config))
    chip_axes(axes[1, 0], ctx, "SAR HH at $t_0$")
    for k, (label, div) in enumerate(fields):
        ax = axes[k % 2, 1 + k // 2]
        show_deformation(ax, div, "div", limit, log=True)
        chip_axes(ax, ctx, f"({chr(98 + k)}) {label}")
    for k in range(len(fields), 2 * (columns - 1)):
        axes[k % 2, 1 + k // 2].set_axis_off()
    fig.colorbar(image, ax=axes, shrink=0.7, label="divergence (1/day)")
    fig.suptitle(
        f"{ctx['id']}: {ctx['t0']:%Y-%m-%d %H:%M} to {ctx['t1']:%Y-%m-%d %H:%M},"
        f" divergence on {STRIDE * PIXEL_M / 1000:g} km blocks",
        fontsize=9,
    )
    save(fig, out / f"models_divergence_{ctx['id']}{scale_tag()}.png")


def figure_case(config: dict, ctx: dict, exp: Path, future_hh: np.ndarray, out: Path) -> None:
    """Prediction case: speed and moved image of reference, wind baseline and U-Net; deformation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrainedModel(exp, device)
    unet = model.predict(ctx["x"])
    wind = apply_wind_factor(ctx["x"][WIND], model.wind_factor)
    fields = {"Reference": ctx["y"], "Wind baseline": wind, "U-Net": unet}
    dt_s = (ctx["t1"] - ctx["t0"]).total_seconds()
    limits = sar_limits(config)
    vmax = max(float(np.nanpercentile(np.hypot(*f) * KM_PER_DAY, 99)) for f in fields.values())
    title = f"{ctx['id']}: {ctx['t0']:%Y-%m-%d %H:%M} to {ctx['t1']:%Y-%m-%d %H:%M}"

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4), constrained_layout=True)
    for k, (name, drift) in enumerate(fields.items()):
        image = show_speed(axes[0, k], drift, vmax)
        chip_axes(axes[0, k], ctx, f"({'abc'[k]}) {name}")
    fig.colorbar(image, ax=axes[0, :], shrink=0.8, label="drift speed (km/day)")
    image = show_sar(axes[1, 0], future_hh, limits)
    chip_axes(axes[1, 0], ctx, r"(d) SAR at $t_0 + \Delta t$")
    for k, name in enumerate(("Wind baseline", "U-Net")):
        show_sar(axes[1, 1 + k], moved_image(ctx["x"][HH], fields[name], dt_s), limits)
        chip_axes(axes[1, 1 + k], ctx, f"({'ef'[k]}) $t_0$ moved by the {name}")
    fig.colorbar(image, ax=axes[1, :], shrink=0.8, label="HH backscatter (dB)")
    fig.suptitle(title, fontsize=9)
    save(fig, out / f"case_speed_{ctx['id']}.png")

    deform = {name: deformation(drift) for name, drift in fields.items()}
    div_limit = max(float(np.nanpercentile(np.abs(deform["Reference"][0]), 99)), 0.1)
    shear_limit = max(float(np.nanpercentile(deform["Reference"][1], 99)), 0.1)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4), constrained_layout=True)
    for k, (name, (div, shear)) in enumerate(deform.items()):
        top = show_deformation(axes[0, k], div, "div", div_limit)
        chip_axes(axes[0, k], ctx, f"({'abc'[k]}) {name}")
        bottom = show_deformation(axes[1, k], shear, "shear", shear_limit)
        chip_axes(axes[1, k], ctx, f"({'def'[k]}) {name}")
    fig.colorbar(top, ax=axes[0, :], shrink=0.8, label="divergence (1/day)")
    fig.colorbar(bottom, ax=axes[1, :], shrink=0.8, label="shear (1/day)")
    fig.suptitle(f"{title}, deformation on {STRIDE * PIXEL_M / 1000:g} km blocks", fontsize=9)
    save(fig, out / f"case_deformation_{ctx['id']}{scale_tag()}.png")


def buoy_pairs(
    buoys: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, max_gap_h: float = 3.0
) -> pd.DataFrame:
    """Buoy positions (EPSG:3413) at t0 and t1, for buoys observed within `max_gap_h` of both."""
    rows = []
    gap = pd.Timedelta(hours=max_gap_h)
    window = buoys[(buoys["time"] >= t0 - gap) & (buoys["time"] <= t1 + gap)]
    for buoy, track in window.groupby("buoy_id"):
        times = track["time"].to_numpy()
        ends = []
        for when in (t0, t1):
            before, after = (
                times[times <= when.to_datetime64()],
                times[times >= when.to_datetime64()],
            )
            if (
                not len(before)
                or not len(after)
                or when - before.max() > gap
                or after.min() - when > gap
            ):
                break
            seconds = (track["time"] - t0).dt.total_seconds().to_numpy()
            target = (when - t0).total_seconds()
            ends.append(
                (np.interp(target, seconds, track["x"]), np.interp(target, seconds, track["y"]))
            )
        if len(ends) == 2:
            rows.append(
                {
                    "buoy_id": buoy,
                    "x0": ends[0][0],
                    "y0": ends[0][1],
                    "x1": ends[1][0],
                    "y1": ends[1][1],
                }
            )
    return pd.DataFrame(rows)


def buoy_validation(config: dict, buoys_csv: Path, out: Path) -> pd.DataFrame:
    """Retrieved 24 h displacement at buoy start positions, for every stack of the runs."""
    buoys = pd.read_csv(
        buoys_csv, skiprows=[1], usecols=["time", "latitude", "longitude", "buoy_id"]
    )
    buoys["time"] = pd.to_datetime(buoys["time"], utc=True).dt.tz_localize(None)
    xs, ys = warp_coords(
        "EPSG:4326", "EPSG:3413", buoys["longitude"].to_numpy(), buoys["latitude"].to_numpy()
    )
    buoys["x"], buoys["y"] = xs, ys
    buoys = buoys.sort_values("time")
    root = resolve_path(config["chips_root"])
    results = []
    for run in config["runs"]:
        for stack in sorted((root / run / "06_stacks").glob("*_stack.tif")):
            with rasterio.open(stack) as src:
                tags, bounds, names = src.tags(), src.bounds, list(src.descriptions)
                times = dict(item.split("=", 1) for item in tags["times"].split(", "))
                t0, t1 = (naive_utc(times[k]) for k in ("t", "t_plus_24"))
                pairs = buoy_pairs(buoys, t0, t1)
                if pairs.empty:
                    continue
                inside = (pairs["x0"].between(bounds.left, bounds.right)) & (
                    pairs["y0"].between(bounds.bottom, bounds.top)
                )
                pairs = pairs[inside]
                if pairs.empty:
                    continue
                bands = [
                    names.index(n) + 1
                    for n in ("future_drift_u_m_s", "future_drift_v_m_s", "valid_sar")
                ]
                values = np.array(
                    list(
                        src.sample(list(zip(pairs["x0"], pairs["y0"], strict=True)), indexes=bands)
                    )
                )
            dt_s = (t1 - t0).total_seconds()
            for (_, pair), (u, v, valid) in zip(pairs.iterrows(), values, strict=True):
                if valid > 0 and np.isfinite(u) and np.isfinite(v):
                    results.append(
                        {
                            "trip_id": tags["trip_id"],
                            "buoy_id": pair["buoy_id"],
                            "buoy_dx": pair["x1"] - pair["x0"],
                            "buoy_dy": pair["y1"] - pair["y0"],
                            "sar_dx": u * dt_s,
                            "sar_dy": -v * dt_s,
                        }
                    )
    table = pd.DataFrame(results)
    assert len(table), "no buoy inside a valid stack area"
    table["epe_m"] = np.hypot(
        table["sar_dx"] - table["buoy_dx"], table["sar_dy"] - table["buoy_dy"]
    )
    table["rel_epe"] = table["epe_m"] / np.hypot(table["buoy_dx"], table["buoy_dy"])
    table.to_csv(out / "buoy_validation.csv", index=False)
    logger.info(
        f"{len(table)} buoy pairs: endpoint error mean {table['epe_m'].mean():.0f} m, median "
        f"{table['epe_m'].median():.0f} m; relative mean {table['rel_epe'].mean():.3f}, "
        f"median {table['rel_epe'].median():.3f}"
    )
    return table


def figure_buoys(table: pd.DataFrame, out: Path) -> None:
    """Scatter of buoy against retrieved displacement, component errors, relative endpoint error."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    for ax, comp, name in ((axes[0, 0], "dx", "x"), (axes[0, 1], "dy", "y")):
        b, s = table[f"buoy_{comp}"] / 1000, table[f"sar_{comp}"] / 1000
        lim = float(np.nanmax(np.abs(np.r_[b, s]))) * 1.05
        ax.scatter(b, s, s=14, edgecolor="k", linewidth=0.3)
        ax.plot([-lim, lim], [-lim, lim], "--", color="grey")
        ax.set(
            xlim=(-lim, lim),
            ylim=(-lim, lim),
            xlabel=f"Buoy d{name} (km)",
            ylabel=f"SAR d{name} (km)",
            title=f"({'ab'[name == 'y']}) {name}-component",
        )
        ax.text(
            0.05,
            0.93,
            f"r = {np.corrcoef(b, s)[0, 1]:.3f}",
            transform=ax.transAxes,
            bbox={"fc": "w"},
        )
        ax.grid(alpha=0.3)
    ex, ey = (
        (table["buoy_dx"] - table["sar_dx"]) / 1000,
        (table["buoy_dy"] - table["sar_dy"]) / 1000,
    )
    axes[1, 0].scatter(ex, ey, s=14, edgecolor="k", linewidth=0.3)
    axes[1, 0].axhline(0, color="grey", lw=0.8)
    axes[1, 0].axvline(0, color="grey", lw=0.8)
    axes[1, 0].set(
        xlabel="dx error (km)", ylabel="dy error (km)", title="(c) Component errors (buoy - SAR)"
    )
    axes[1, 0].text(
        0.03,
        0.88,
        f"$\\mu_x$ = {1000 * ex.mean():.0f} m, $\\sigma_x$ = {1000 * ex.std():.0f} m\n"
        f"$\\mu_y$ = {1000 * ey.mean():.0f} m, $\\sigma_y$ = {1000 * ey.std():.0f} m",
        transform=axes[1, 0].transAxes,
        fontsize=8,
        bbox={"fc": "w"},
    )
    axes[1, 0].grid(alpha=0.3)
    rel = table["rel_epe"][table["rel_epe"] > 0]
    edges = np.logspace(np.log10(rel.min()), np.log10(rel.max()), 30)
    axes[1, 1].hist(rel, bins=edges, edgecolor="k", linewidth=0.3)
    mu, sigma = np.log(rel).mean(), np.log(rel).std()
    grid = np.logspace(np.log10(rel.min()), np.log10(rel.max()), 200)
    density = np.exp(-((np.log(grid) - mu) ** 2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))
    widths = np.log(edges[1]) - np.log(edges[0])
    axes[1, 1].plot(grid, density * len(rel) * widths, "k--", label="lognormal fit")
    axes[1, 1].set(
        xscale="log",
        xlabel="relative endpoint error (log scale)",
        ylabel="count",
        title="(d) Error distribution",
    )
    axes[1, 1].text(
        0.03,
        0.85,
        f"$\\mu$ = {rel.mean():.3f}\n$\\sigma$ = {rel.std():.3f}\nn = {len(rel)}",
        transform=axes[1, 1].transAxes,
        fontsize=8,
        bbox={"fc": "w"},
    )
    axes[1, 1].legend(fontsize=8)
    save(fig, out / "buoy_validation.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("figure", choices=["retrieval", "buoys", "models", "case"])
    parser.add_argument("--chip", default="auto")
    parser.add_argument("--stage1-config", type=Path)
    parser.add_argument("--buoys", type=Path)
    parser.add_argument("--experiments", nargs="+", default=None)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--deform-km", type=float, default=DEFAULT_STRIDE * PIXEL_M / 1000)
    args = parser.parse_args()
    global STRIDE
    STRIDE = max(round(args.deform_km * 1000 / PIXEL_M), 1)
    config = load_config(args.config)
    setup_logging(config, f"14_figures_{args.figure}")
    exp = experiment_dir(config)
    out = exp / "figures"
    out.mkdir(exist_ok=True)

    if args.figure == "buoys":
        assert args.buoys, "give --buoys"
        figure_buoys(buoy_validation(config, args.buoys, out), out)
        return
    ctx = chip_context(find_chip(exp, args.chip), config["sar_db_bounds"])
    if args.figure == "models":
        names = args.experiments or [config["experiment"]]
        labels = args.labels or names
        assert len(labels) == len(names), "give one label per experiment"
        figure_models(config, ctx, [exp.parent / n for n in names], labels, out)
        return
    assert args.stage1_config, "give --stage1-config for the SAR image at t+24 h"
    future = future_hh_db(ctx, pass_search_dirs(load_stage1_config(args.stage1_config)))
    if args.figure == "retrieval":
        figure_retrieval(config, ctx, future, out)
    else:
        figure_case(config, ctx, exp, future, out)


if __name__ == "__main__":
    main()
