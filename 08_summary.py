"""Task 08: month summary and sanity checks from the stacks index, chips, logs and passes QC.
"""

# %%
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from loguru import logger
from tqdm import tqdm

from icebox_step1 import carra1, summary
from icebox_step1.config import REPO_ROOT, load_config, pass_search_dirs, run_dir, setup_logging
from icebox_step1.snap import collect_qc_for, pass_name
from icebox_step1.triplets import load_triplets

TASK_NAME = "08_summary"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
INTERACTIVE = bool(os.environ.get("DISPLAY"))
if not INTERACTIVE:
    matplotlib.use("Agg")
# pylint: disable-next=wrong-import-position,wrong-import-order,ungrouped-imports
import matplotlib.pyplot as plt  # noqa: E402

ROLE_SUFFIX = ("minus", "zero", "plus")
BAND_WIND_U, BAND_WIND_V, BAND_FUT_U, BAND_FUT_V, BAND_PAST_U, BAND_PAST_V = 6, 7, 8, 9, 4, 5
FLAG_MIN_GOOD_VECTORS = 1000
FLAG_MIN_MEDIAN_SPEED_M_S = 0.02  # dark smooth ice / almost no drift
FLAG_MIN_USABLE_KM2 = 10_000
FLAG_MAX_FT_PM_PX = 0.1
FLAG_MAX_ICE_REJECT_SHARE = 0.1  # share of valid area removed by the ice-chart rule (land, water)
PILOT_RATIO_PCT = (1.0, 3.5)
PILOT_TURN_DEG = (20.0, 60.0)
N_EXAMPLE_CHIPS = 3
ARROW_PX = 64


# %%
def flag_triplets(table: pd.DataFrame) -> pd.DataFrame:
    """Add a `flags` column with the reasons a triplet deserves a manual look.
    """
    flags = []
    for _, row in table.iterrows():
        found = []
        if min(row["pm_kept_past"], row["pm_kept_future"]) < FLAG_MIN_GOOD_VECTORS:
            found.append("few good vectors")
        if row["median_future_speed_m_s"] < FLAG_MIN_MEDIAN_SPEED_M_S:
            found.append("very low drift (dark smooth ice?)")
        if row["usable_km2"] < FLAG_MIN_USABLE_KM2:
            found.append("small usable area")
        ft = max(abs(row[c]) for c in table.columns if c.startswith("ft_minus_pm_"))
        if ft > FLAG_MAX_FT_PM_PX:
            found.append(f"FT-PM {ft:.2f} px")
        if (
            row["valid_km2"] > 0
            and 1 - row["icechart_ok_km2"] / row["valid_km2"] > FLAG_MAX_ICE_REJECT_SHARE
        ):
            found.append("ice chart removes much area (land / water)")
        flags.append("; ".join(found))
    return table.assign(flags=flags)


def failed_ids(log_dir: Path, done: set[str]) -> dict[str, str]:
    """Triplets that failed in task 06 and still have no stack.
    """
    errors: dict[str, str] = {}
    pattern = re.compile(r"\| (\d{8}T\d{4}): FAILED: (.*)$")
    for log in sorted(log_dir.glob("06_stacks_*.log")):
        for line in log.read_text(encoding="utf-8").splitlines():
            match = pattern.search(line)
            if match:
                errors[match.group(1)] = match.group(2)
    return {i: e for i, e in errors.items() if i not in done}


def triplet_status(config: dict, base: Path, stacks: pd.DataFrame) -> dict:
    """Count triplets processed / failed / excluded / pending.
    """
    triplets = load_triplets(base / "02_triplets" / f"triplets_{config['run_name']}.csv")
    ids = {pd.Timestamp(t).strftime("%Y%m%dT%H%M") for t in triplets["t"]}
    exclude = config.get("exclude_t_from")
    excluded = set()
    if exclude:
        excluded = {
            i
            for i, t in zip(sorted(ids), sorted(triplets["t"]), strict=True)
            if pd.Timestamp(t) >= pd.Timestamp(exclude, tz="UTC")
        }
    done = set(stacks["trip_id"])
    failed = failed_ids(base / "logs", done)
    pending = ids - done - excluded - set(failed)
    return {
        "triplets_in_list": len(ids),
        "processed": len(done),
        "failed": failed,
        "excluded": len(excluded),
        "pending": len(pending),
    }


def hv_share_per_pass(base: Path, config: dict, trip_ids: set[str]) -> pd.DataFrame:
    """HV-below-noise share of every pass used by the processed triplets.
    """
    triplets = load_triplets(base / "02_triplets" / f"triplets_{config['run_name']}.csv")
    used = set()
    for _, row in triplets.iterrows():
        if pd.Timestamp(row["t"]).strftime("%Y%m%dT%H%M") in trip_ids:
            used |= {pass_name(row[f"names_{s}"].split(";")) for s in ROLE_SUFFIX}
    qc = collect_qc_for(sorted(used), pass_search_dirs(config))
    assert not qc.empty, "no QC JSON found for the passes of the processed triplets"
    return qc[["name", "hv_below_noise_share"]]


# %%
def chip_wind_drift(path: Path) -> tuple[dict[str, float], tuple[float, float], tuple]:
    """Wind-drift statistics and the chip-mean CARRA2 wind of one chip.
    """
    with rasterio.open(path) as src:
        data = src.read()
        bounds = tuple(src.bounds)
    wind_u, wind_v = data[BAND_WIND_U - 1], data[BAND_WIND_V - 1]
    stats = summary.wind_drift_stats(wind_u, wind_v, data[BAND_FUT_U - 1], data[BAND_FUT_V - 1])
    return stats, (float(wind_u.mean()), -float(wind_v.mean())), bounds


def compare_with_carra1(
    chips_table: pd.DataFrame, triplet_times: dict[str, str], carra1_dir: Path
) -> pd.DataFrame:
    """Per-chip CARRA2 versus CARRA1-East future-mean wind for chips inside the CARRA1 domain.
    """
    month = pd.Timestamp(next(iter(triplet_times.values())))
    first_file = carra1.month_file(carra1_dir, "10u", month.year, month.month)
    with xr.open_dataset(first_file) as ds:
        x3413, y3413, ex, ey, crs = carra1.grid_in_3413(ds)
        domain = ds[["x", "y"]].load()
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows = []
    for _, chip in tqdm(
        chips_table.iterrows(), total=len(chips_table), desc="carra1", mininterval=10
    ):
        left, bottom, right, top = chip["bounds"]
        row = {"chip_id": chip["chip_id"], "inside_carra1": False}
        if carra1.box_inside_domain(chip["bounds"], crs, domain):
            near = (x3413 >= left) & (x3413 <= right) & (y3413 >= bottom) & (y3413 <= top)
            if near.sum() >= carra1.MIN_POINTS_IN_BOX:
                if chip["trip_id"] not in cache:
                    wx, wy, _, _ = carra1.mean_wind_3413(
                        carra1_dir, pd.Timestamp(triplet_times[chip["trip_id"]]), ex, ey
                    )
                    cache = {chip["trip_id"]: (wx, wy)}
                wx, wy = cache[chip["trip_id"]]
                wind1 = (float(wx[near].mean()), float(wy[near].mean()))
                row.update(
                    inside_carra1=True,
                    wind1_x=wind1[0],
                    wind1_y=wind1[1],
                    **summary.wind_difference((chip["wind2_x"], chip["wind2_y"]), wind1),
                )
        rows.append(row)
    return pd.DataFrame(rows)


# %%
def finish(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    logger.info(f"figure saved: {path}")
    if not INTERACTIVE:
        plt.close(fig)


def fig_triplets(table: pd.DataFrame, path: Path) -> None:
    """Figure 1: usable area, good vectors and median drift speed per triplet.
    """
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    t = pd.to_datetime(table["time_t"], utc=True)
    axes[0].bar(t, table["usable_km2"] / 1000, width=0.04)
    axes[0].set_ylabel("usable area (1000 km2)")
    axes[1].plot(t, table["pm_kept_past"], "o", label="past pair")
    axes[1].plot(t, table["pm_kept_future"], "s", label="future pair")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("good PM vectors")
    axes[1].legend()
    axes[2].plot(t, table["median_future_speed_m_s"], "o")
    axes[2].set_ylabel("median drift (m/s)")
    fig.suptitle("Task 08: per-triplet overview")
    finish(fig, path)


def fig_wind_drift(chips_table: pd.DataFrame, path: Path) -> None:
    """Figure 2: drift versus wind speed and turning angle per kept chip.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].scatter(chips_table["wind_m_s"], chips_table["drift_m_s"], s=10)
    axes[0].plot(
        [0, chips_table["wind_m_s"].max()],
        [0, 0.02 * chips_table["wind_m_s"].max()],
        "k--",
        label="2 % of wind",
    )
    axes[0].set(xlabel="wind (m/s)", ylabel="drift (m/s)")
    axes[0].legend()
    axes[1].hist(chips_table["drift_wind_ratio_pct"], bins=30)
    axes[1].set(xlabel="drift / wind (%)", ylabel="chips")
    axes[2].hist(chips_table["turning_right_deg"], bins=30)
    axes[2].set(xlabel="drift turned right of wind (deg)", ylabel="chips")
    finish(fig, path)


def fig_carra(compare: pd.DataFrame, path: Path) -> None:
    """Figure 3: CARRA2 minus CARRA1-East wind differences.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(compare["speed_diff_m_s"], bins=20)
    axes[0].set(xlabel="CARRA2 - CARRA1 speed (m/s)", ylabel="chips")
    axes[1].hist(compare["direction_diff_deg"], bins=20)
    axes[1].set(xlabel="direction difference (deg)", ylabel="chips")
    axes[2].scatter(
        np.hypot(compare["wind1_x"], compare["wind1_y"]),
        np.hypot(compare["wind1_x"], compare["wind1_y"]) + compare["speed_diff_m_s"],
        s=10,
    )
    axes[2].plot([0, 15], [0, 15], "k--")
    axes[2].set(xlabel="CARRA1-East speed (m/s)", ylabel="CARRA2 speed (m/s)")
    finish(fig, path)


def fig_examples(chips_table: pd.DataFrame, path: Path) -> None:
    """Figure 4: past versus future drift speed of a few example chips (slow, median, fast).
    """
    ordered = chips_table.sort_values("drift_m_s")
    picks = ordered.iloc[np.linspace(0, len(ordered) - 1, N_EXAMPLE_CHIPS).astype(int)]
    fig, axes = plt.subplots(N_EXAMPLE_CHIPS, 2, figsize=(9, 4.2 * N_EXAMPLE_CHIPS))
    for row, (_, chip) in enumerate(picks.iterrows()):
        with rasterio.open(chip["file"]) as src:
            data = src.read()
        for col, (name, band_u, band_v) in enumerate(
            (("past", BAND_PAST_U, BAND_PAST_V), ("future", BAND_FUT_U, BAND_FUT_V))
        ):
            u, v = data[band_u - 1], data[band_v - 1]
            ax = axes[row, col]
            image = ax.imshow(np.hypot(u, v), vmin=0, vmax=0.4, cmap="viridis")
            ys, xs = np.mgrid[
                ARROW_PX // 2 : u.shape[0] : ARROW_PX, ARROW_PX // 2 : u.shape[1] : ARROW_PX
            ]
            ax.quiver(xs, ys, u[ys, xs], v[ys, xs], color="white", angles="xy")
            ax.set_title(f"{chip['chip_id']} {name} drift (m/s)", fontsize=9)
            ax.axis("off")
    fig.colorbar(image, ax=axes, shrink=0.6, label="speed (m/s)")
    finish(fig, path)


# %%
def write_report(path: Path, result: dict) -> None:
    """Write the month report as Markdown.
    """
    lines = ["# Month report " + result["run_name"], ""]
    for key, value in result.items():
        if key != "run_name":
            lines.append(f"- **{key}**: {json.dumps(value, default=str)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stats_of(values: pd.Series) -> dict[str, float]:
    """Min / median / max of a series.
    """
    return {
        k: round(float(v), 3)
        for k, v in zip(
            ("min", "median", "max"), (values.min(), values.median(), values.max()), strict=True
        )
    }


def main(config_path: Path) -> int:  # pylint: disable=too-many-statements
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 08 start, config={config_path}, log={log_file}")
    base = run_dir(config)
    out_dir = base / TASK_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    stacks_path, chips_path = (
        base / "06_stacks" / "stacks_index.csv",
        base / "07_chips" / "chips_index.csv",
    )
    if not (stacks_path.is_file() and chips_path.is_file()):
        logger.error(f"missing {stacks_path} or {chips_path}: run tasks 06 and 07 first")
        return 1
    stacks = flag_triplets(pd.read_csv(stacks_path))
    chips_index = pd.read_csv(chips_path)
    status = triplet_status(config, base, stacks)
    logger.info(f"triplets: {json.dumps({k: v for k, v in status.items() if k != 'failed'})}")
    for trip_id, message in status["failed"].items():
        logger.warning(f"failed triplet {trip_id}: {message}")
    kept = chips_index[chips_index["kept"]].copy()
    rejected = chips_index[~chips_index["kept"]]
    reasons: dict[str, int] = {}
    for text in rejected["reject_reason"].fillna(""):
        for reason in filter(None, text.split("; ")):
            rule = " ".join(reason.split(" ")[:2])
            reasons[rule] = reasons.get(rule, 0) + 1
    logger.info(
        f"chips: candidates={len(chips_index)}, kept={len(kept)}, rejected by rule={reasons}"
    )

    rows = []
    for _, chip in tqdm(kept.iterrows(), total=len(kept), desc="chips", mininterval=10):
        stats, wind2, bounds = chip_wind_drift(Path(chip["file"]))
        rows.append(
            {
                "chip_id": chip["chip_id"],
                "trip_id": chip["trip_id"],
                "file": chip["file"],
                "centre_lat": chip["centre_lat"],
                "centre_lon": chip["centre_lon"],
                **stats,
                "wind2_x": wind2[0],
                "wind2_y": wind2[1],
                "bounds": bounds,
            }
        )
    chip_stats = pd.DataFrame(rows)
    logger.info(
        f"wind-drift: ratio % {stats_of(chip_stats['drift_wind_ratio_pct'])}, turning right deg "
        f"{stats_of(chip_stats['turning_right_deg'])}, pilot ranges {PILOT_RATIO_PCT} % "
        f"and {PILOT_TURN_DEG} deg"
    )
    carra1_dir = Path(config["carra1_east_dir"])
    compare = pd.DataFrame()
    if carra1.month_file(carra1_dir, "10u", 2019, 4).is_file() or carra1_dir.is_dir():
        times = dict(zip(stacks["trip_id"], stacks["time_t"], strict=True))
        compare = compare_with_carra1(chip_stats, times, carra1_dir)
        inside = compare[compare["inside_carra1"]]
        logger.info(
            f"carra1: {len(inside)} chips inside the CARRA1-East domain, "
            f"{len(compare) - len(inside)} outside"
        )
        if len(inside):
            logger.info(
                f"carra2 minus carra1: speed m/s {stats_of(inside['speed_diff_m_s'])}, "
                f"direction deg {stats_of(inside['direction_diff_deg'])}"
            )
            fig_carra(inside, out_dir / "08p03_carra2_vs_carra1.png")
    else:
        logger.warning(f"CARRA1-East not reachable at {carra1_dir}: comparison skipped")
    if len(compare):
        chip_stats = chip_stats.merge(compare, on="chip_id", how="left")
    chip_stats.drop(columns=["bounds"]).to_csv(out_dir / "chip_summary.csv", index=False)
    stacks.to_csv(out_dir / "triplet_summary.csv", index=False)
    flagged = stacks[stacks["flags"] != ""]
    for _, row in flagged.iterrows():
        logger.warning(f"flag {row['trip_id']}: {row['flags']}")
    hv = hv_share_per_pass(base, config, set(stacks["trip_id"]))
    logger.info(
        f"HV below -35 dB share per pass: {stats_of(hv['hv_below_noise_share'])} (n={len(hv)})"
    )
    fig_triplets(stacks, out_dir / "08p01_triplet_overview.png")
    fig_wind_drift(chip_stats, out_dir / "08p02_wind_drift_check.png")
    fig_examples(chip_stats, out_dir / "08p04_example_chips.png")
    result = {
        "run_name": config["run_name"],
        "triplets": {k: v for k, v in status.items() if k != "failed"}
        | {"failed_detail": status["failed"]},
        "chips": {"candidates": len(chips_index), "kept": len(kept), "rejected_by_rule": reasons},
        "good_pm_vectors_past": stats_of(stacks["pm_kept_past"]),
        "good_pm_vectors_future": stats_of(stacks["pm_kept_future"]),
        "ft_minus_pm_px_max_abs": float(
            stacks[[c for c in stacks.columns if c.startswith("ft_minus_pm_")]].abs().max().max()
        ),
        "hv_below_35dB_share": stats_of(hv["hv_below_noise_share"]),
        "median_drift_m_s_per_triplet": stats_of(stacks["median_future_speed_m_s"]),
        "wind_drift_ratio_pct": stats_of(chip_stats["drift_wind_ratio_pct"]),
        "wind_drift_turning_right_deg": stats_of(chip_stats["turning_right_deg"]),
        "carra1_comparison_chips_inside": int(compare["inside_carra1"].sum())
        if len(compare)
        else 0,
        "carra1_comparison_chips_outside": int((~compare["inside_carra1"]).sum())
        if len(compare)
        else 0,
        "flagged_triplets": {r["trip_id"]: r["flags"] for _, r in flagged.iterrows()},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    write_report(out_dir / "month_report.md", result)
    logger.info(f"summary: {json.dumps(result, default=str)}")
    if INTERACTIVE:
        plt.show()
    return 0


# %%
if __name__ == "__main__":
    sys.exit(main(DEFAULT_CONFIG if len(sys.argv) < 2 else Path(sys.argv[1])))

# %%
