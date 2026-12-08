"""Task 12: evaluate a trained U-Net against persistence and a wind-factor baseline."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm

from icebox_step1.chips import INPUT_BANDS
from icebox_unet.config import experiment_dir, load_config, setup_logging
from icebox_unet.data import (
    PAST,
    WIND,
    drift_from_target,
    input_indices,
    load_norm_stats,
    load_wind_factor,
    preprocess,
    read_chip,
    target_kind,
    vector_drift,
    vector_file,
)
from icebox_unet.dataset import ChipDataset
from icebox_unet.metrics import (
    METRICS,
    PooledDeformation,
    PooledMetrics,
    apply_wind_factor,
    coarse_deformation,
    drift_metrics,
    field_rmse,
    sample_at,
)
from icebox_unet.model import UNet

plt.switch_backend("Agg")


def with_skill(table: pd.DataFrame) -> pd.DataFrame:
    """Add skill against persistence, 1 - MSE / MSE_persistence, from mean vector RMSE per model."""
    table = table.copy()
    table["skill_vs_persistence"] = (
        1.0 - table["rmse_vec"] ** 2 / table.loc["persistence", "rmse_vec"] ** 2
    )
    return table


DEFORMATION_BLOCK = 128
REGIMES = {
    "dist_land_km": [0, 50, 150, np.inf],
    "dist_open_water_km": [0, 50, 150, np.inf],
}


def mean_or_nan(values: np.ndarray) -> float:
    """Mean of the finite values, NaN if there are none (chips smaller than three blocks)."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def chip_attributes(chips: pd.DataFrame) -> pd.DataFrame | None:
    """Land and open-water distances of the chips from task 13, if it has run."""
    paths = {Path(f).parents[2] / "chip_attributes.csv" for f in chips["file"]}
    tables = [pd.read_csv(p) for p in sorted(paths) if p.is_file()]
    if not tables:
        return None
    return pd.concat(tables)[["chip_id", "dist_land_km", "dist_open_water_km"]]


def regime_skill(group: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Skill of U-Net and wind against persistence from per-chip MSEs (`<prefix><model>`)."""
    pers = group[f"{prefix}persistence"].sum()
    return {f"{prefix}skill_{m}": 1 - group[f"{prefix}{m}"].sum() / pers for m in ("unet", "wind")}


def regime_table(compare: pd.DataFrame) -> pd.DataFrame:
    """Skill per regime: distance to land and open water, wind speed, deformation, best baseline."""
    compare = compare.copy()
    for name in ("unet", "persistence", "wind"):
        compare[f"mse_{name}"] = compare[f"rmse_{name}"] ** 2
    bins = {}
    for column, edges in REGIMES.items():
        if column in compare:
            bins[column] = pd.cut(compare[column], edges, right=False)
    for column in ("wind_speed", "deformation"):
        if compare[column].nunique() >= 3:
            bins[column] = pd.qcut(compare[column], 3, labels=["low", "middle", "high"])
    bins["best_baseline"] = compare["best_baseline"]
    rows = []
    for column, labels in bins.items():
        for label, group in compare.groupby(labels, observed=True):
            row = {"regime": column, "bin": str(label), "chips": len(group)}
            row |= regime_skill(group, "mse_")
            if "vec_mse_unet" in group:
                row |= regime_skill(group, "vec_mse_")
            rows.append(row)
    return pd.DataFrame(rows)


def preview(path: Path, title: str, fields: dict[str, np.ndarray], sar_db: np.ndarray) -> None:
    """Speed maps of the reference and each forecast, with sparse arrows, next to HH backscatter."""
    fig, axes = plt.subplots(
        1, len(fields) + 1, figsize=(4 * (len(fields) + 1), 4.3), constrained_layout=True
    )
    axes[0].imshow(sar_db, cmap="gray")
    axes[0].set_title("HH (dB)")
    vmax = np.nanpercentile(np.hypot(*fields["reference"]), 99)
    step = max(sar_db.shape[0] // 16, 1)
    rows, cols = np.mgrid[step // 2 : sar_db.shape[0] : step, step // 2 : sar_db.shape[1] : step]
    for ax, (name, uv) in zip(axes[1:], fields.items(), strict=True):
        image = ax.imshow(np.hypot(*uv), cmap="viridis", vmin=0, vmax=vmax)
        ax.quiver(
            cols,
            rows,
            uv[0][rows, cols],
            uv[1][rows, cols],
            color="w",
            angles="xy",
            scale_units="xy",
            scale=vmax / step,
            width=0.004,
        )
        ax.set_title(name)
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(image, ax=axes[1:], shrink=0.8, label="speed (m/s)")
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    """Predict every chip of a split and compare with the baselines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default="best_val")
    parser.add_argument("--previews", type=int, default=6)
    parser.add_argument("--workers", type=int, default=max(int(os.environ.get("NSLOTS", 4)) - 1, 0))
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config, f"12_unet_evaluate_{args.split}")
    out = experiment_dir(config)
    eval_dir = out / f"eval_{args.split}"
    (eval_dir / "previews").mkdir(parents=True, exist_ok=True)
    bounds = config["sar_db_bounds"]

    chips = pd.read_csv(out / "chips.csv", keep_default_na=False)
    chips = chips[chips["split"] == args.split].reset_index(drop=True)
    assert len(chips), f"no chips in split {args.split}"
    files = chips["file"].tolist()
    kind = target_kind(config)
    factor = load_wind_factor(out / "wind_factor.json")
    inputs = input_indices(config)
    logger.info(f"wind factor |a|={factor[0]:.4f}, angle={factor[1]:.1f} deg; target {kind}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(
        out / "checkpoints" / f"{args.checkpoint}.pt", map_location=device, weights_only=False
    )
    model = UNet(in_channels=len(inputs), out_channels=2, **state["config"]["model"])
    model.load_state_dict(state["model"])
    model = model.to(device).eval()
    logger.info(
        f"{args.checkpoint}.pt from epoch {state['epoch']}; {len(files)} chips in {args.split}"
    )

    norm = load_norm_stats(out / "norm_stats.json", kind)
    y_mean, y_std = norm[2], norm[3]
    dataset = ChipDataset([Path(f) for f in files], norm, bounds, inputs, kind, factor)
    data = torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=args.workers)
    show = set(np.linspace(0, len(files) - 1, min(args.previews, len(files))).astype(int))
    rows, compare = [], []
    names = ("unet", "persistence", "wind")
    pooled = {name: PooledMetrics() for name in names}
    pooled_vec = {name: PooledMetrics() for name in names}
    deform = {name: PooledDeformation(DEFORMATION_BLOCK) for name in names}
    has_vectors = vector_file(Path(files[0])).is_file()
    logger.info(f"tracked vectors {'found' if has_vectors else 'not found (run task 13)'}")
    with torch.no_grad():
        for batch in tqdm(data, desc="evaluate", mininterval=10):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(batch["x"].to(device)).float().cpu().numpy()
            for k, i in enumerate(batch["index"].tolist()):
                x, truth = preprocess(read_chip(Path(files[i])), bounds)
                forecasts = {
                    "unet": drift_from_target(x, pred[k] * y_std + y_mean, kind, factor),
                    "persistence": x[PAST],
                    "wind": apply_wind_factor(x[WIND], factor),
                }
                chip = {"chip_id": chips.at[i, "chip_id"], "month": chips.at[i, "month"]}
                extra = {
                    "wind_speed": float(np.nanmean(np.hypot(*x[WIND]))),
                    "deformation": mean_or_nan(
                        np.hypot(*coarse_deformation(truth, DEFORMATION_BLOCK))
                    ),
                }
                if has_vectors:
                    vec = vector_drift(Path(files[i]), truth.shape[1:])
                    vr, vc = np.nonzero(np.isfinite(vec[0]))
                    vec_truth = sample_at(vec, vr, vc)
                for name, uv in forecasts.items():
                    rows.append({**chip, "model": name, **drift_metrics(uv, truth)})
                    pooled[name].add(uv, truth)
                    deform[name].add(uv, truth)
                    if has_vectors:
                        at_vec = sample_at(uv, vr, vc)
                        pooled_vec[name].add(at_vec, vec_truth)
                        extra[f"vec_mse_{name}"] = float(
                            np.nanmean(np.sum((at_vec - vec_truth) ** 2, axis=0))
                        )
                compare.append(
                    {
                        **chip,
                        **extra,
                        **{f"rmse_{n}": field_rmse(uv, truth) for n, uv in forecasts.items()},
                        "unet_to_persistence": field_rmse(
                            forecasts["unet"], forecasts["persistence"]
                        ),
                        "unet_to_wind": field_rmse(forecasts["unet"], forecasts["wind"]),
                    }
                )
                if i in show:
                    preview(
                        eval_dir / "previews" / f"{Path(files[i]).stem}.png",
                        Path(files[i]).stem,
                        {"reference": truth, **forecasts},
                        x[INPUT_BANDS.index("sar_hh_gamma0")],
                    )

    per_chip = pd.DataFrame(rows)
    per_chip.to_csv(eval_dir / "per_chip.csv", index=False)
    summary = with_skill(per_chip.groupby("model")[list(METRICS)].mean())
    summary.to_csv(eval_dir / "summary.csv")
    by_month = per_chip.groupby(["month", "model"])[list(METRICS)].mean()
    by_month = pd.concat({m: with_skill(t.droplevel(0)) for m, t in by_month.groupby(level=0)})
    by_month.to_csv(eval_dir / "summary_by_month.csv")

    compare = pd.DataFrame(compare)
    compare["best_baseline"] = np.where(
        compare["rmse_persistence"] < compare["rmse_wind"], "persistence", "wind"
    )
    compare["unet_closer_to"] = np.where(
        compare["unet_to_persistence"] < compare["unet_to_wind"], "persistence", "wind"
    )
    compare["unet_beats_both"] = compare["rmse_unet"] < compare[
        ["rmse_persistence", "rmse_wind"]
    ].min(axis=1)
    compare.to_csv(eval_dir / "chip_compare.csv", index=False)
    table = pd.crosstab(compare["best_baseline"], compare["unet_closer_to"], margins=True)
    table.to_csv(eval_dir / "baseline_followed.csv")
    pooled_table = pd.DataFrame({n: m.result(pooled["persistence"]) for n, m in pooled.items()}).T
    pooled_table.index.name = "model"
    pooled_table.to_csv(eval_dir / "summary_pooled.csv")
    deform_table = pd.DataFrame({n: d.result() for n, d in deform.items()}).T
    deform_table.index.name = "model"
    deform_table.to_csv(eval_dir / f"summary_deformation_{DEFORMATION_BLOCK // 10}km.csv")
    if has_vectors:
        persistence = pooled_vec["persistence"]
        vec_table = pd.DataFrame({n: m.result(persistence) for n, m in pooled_vec.items()}).T
        vec_table.index.name = "model"
        vec_table.to_csv(eval_dir / "summary_vectors.csv")
    attributes = chip_attributes(chips)
    if attributes is not None:
        compare = compare.merge(attributes, on="chip_id", how="left")
    regimes = regime_table(compare)
    regimes.to_csv(eval_dir / "summary_by_regime.csv", index=False)
    logger.info("\n" + summary.round(4).to_string())
    logger.info("pixel-pooled metrics:\n" + pooled_table.round(4).to_string())
    logger.info(
        f"deformation on {DEFORMATION_BLOCK / 10:.1f} km blocks (1/day):\n"
        + deform_table.round(4).to_string()
    )
    if has_vectors:
        logger.info("at tracked vectors only:\n" + vec_table.round(4).to_string())
    logger.info("skill by regime:\n" + regimes.round(3).to_string(index=False))
    logger.info(
        "skill vs persistence per month:\n"
        + by_month["skill_vs_persistence"].unstack().round(3).to_string()
    )
    logger.info(
        "best baseline per chip (rows) vs baseline the U-Net is closer to (columns):\n"
        + table.to_string()
    )
    logger.info(
        f"U-Net beats both baselines on {compare['unet_beats_both'].mean():.1%} of the chips"
    )


if __name__ == "__main__":
    main()
