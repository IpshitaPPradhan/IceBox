"""Task 10: chip table with the train/validation/test split, and normalisation statistics."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from loguru import logger
from tqdm import tqdm

from icebox_unet.config import experiment_dir, load_config, resolve_path, setup_logging
from icebox_unet.data import (
    ChannelStats,
    chip_table,
    fit_wind_factor,
    preprocess,
    read_chip,
    save_norm_stats,
    save_wind_factor,
    split_chips,
    target_field,
    target_kind,
)


def chip_sums(task: tuple) -> tuple[ChannelStats, ChannelStats]:
    """Input and target sums of a group of chips (runs in a worker process)."""
    files, bounds, kind, factor = task
    x_stats, y_stats = ChannelStats(7), ChannelStats(2)
    for f in files:
        x, y = preprocess(read_chip(Path(f)), bounds)
        x_stats.add(x)
        y_stats.add(target_field(x, y, kind, factor))
    return x_stats, y_stats


def main() -> None:
    """Build the chip table and the statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", 4)))
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config, "10_unet_data")
    out = experiment_dir(config)

    chips = chip_table(resolve_path(config["chips_root"]), config["runs"])
    chips["split"] = split_chips(chips, config["split"])
    missing = [f for f in chips["file"] if not Path(f).is_file()]
    assert not missing, f"{len(missing)} chip files missing, first: {missing[0]}"
    chips.to_csv(out / "chips.csv", index=False)
    counts = (
        chips.assign(split=chips["split"].replace("", "gap")).groupby(["month", "split"]).size()
    )
    counts = counts.unstack(fill_value=0)
    counts.to_csv(out / "split_counts.csv")
    per_split = chips["split"].replace("", "none").value_counts().to_dict()
    logger.info(f"{len(chips)} chips; per split: {per_split}")

    train = chips.loc[chips["split"] == "train", "file"].tolist()
    assert train, "no training chips"
    kind = target_kind(config)
    factor = fit_wind_factor(train, config["sar_db_bounds"])
    save_wind_factor(out / "wind_factor.json", factor)
    logger.info(
        f"wind factor |a|={factor[0]:.4f}, angle={factor[1]:.1f} deg (image axes); target {kind}"
    )
    limit = config.get("stats_max_chips")
    if limit and len(train) > limit:
        train = list(np.random.default_rng(0).choice(train, size=limit, replace=False))
    groups = [train[i :: args.workers * 4] for i in range(args.workers * 4)]
    x_stats, y_stats = ChannelStats(7), ChannelStats(2)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [(g, config["sar_db_bounds"], kind, factor) for g in groups if g]
        for x_part, y_part in tqdm(
            pool.map(chip_sums, tasks), total=len(tasks), desc="stats", mininterval=10
        ):
            x_stats.merge(x_part)
            y_stats.merge(y_part)
    stats = save_norm_stats(out / "norm_stats.json", x_stats, y_stats, len(train), kind)
    for group in ("inputs", "targets"):
        for band, s in stats[group].items():
            logger.info(f"{band:22s} mean={s['mean']:9.4f} std={s['std']:8.4f}")


if __name__ == "__main__":
    main()
