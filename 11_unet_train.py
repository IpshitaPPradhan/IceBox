"""Task 11: train the U-Net on the training chips, with early stopping on the validation loss."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader

from icebox_unet.config import experiment_dir, load_config, setup_logging
from icebox_unet.data import (
    input_indices,
    load_norm_stats,
    load_wind_factor,
    target_kind,
    target_source,
)
from icebox_unet.dataset import ChipDataset
from icebox_unet.losses import DriftLoss
from icebox_unet.model import UNet

DEFAULTS = {
    "batch_size": 16,
    "lr": 3e-4,
    "epochs": 100,
    "patience": 15,
    "amp": "bf16",
    "div_weight": 10.0,
    "div_quantile": 0.9,
    "div_min_frac": 0.001,
    "lr_factor": 0.5,
    "lr_patience": 5,
    "seed": 0,
}


def loader(
    files: list[str], norm: tuple, config: dict, factor: tuple, train: bool, workers: int
) -> DataLoader:
    """Data loader over a list of chips."""
    dataset = ChipDataset(
        [Path(f) for f in files],
        norm,
        config["sar_db_bounds"],
        inputs=input_indices(config),
        target=target_kind(config),
        wind_factor=factor,
        source=target_source(config),
    )
    return DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=train,
        drop_last=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def run_epoch(
    model, data, loss_fn, device, amp_dtype, optimizer=None, max_steps=None
) -> dict[str, float]:
    """One pass over a loader; trains when an optimizer is given."""
    model.train(optimizer is not None)
    sums: dict[str, float] = {}
    steps = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in data:
            x = (
                batch["x"]
                .to(device, non_blocking=True)
                .contiguous(memory_format=torch.channels_last)
            )
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(x)
            terms = loss_fn(pred, y, mask)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                terms["loss"].backward()
                optimizer.step()
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach())
            steps += 1
            if max_steps and steps >= max_steps:
                break
    assert steps > 0, "empty loader"
    return {key: value / steps for key, value in sums.items()}


def main() -> None:
    """Train and keep the best checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=max(int(os.environ.get("NSLOTS", 4)) - 1, 0))
    args = parser.parse_args()
    config = load_config(args.config)
    config["train"] = {**DEFAULTS, **config["train"]}
    assert target_source(config) == "field" or config["train"]["div_weight"] == 0, (
        "the divergence loss needs a dense target: set div_weight 0 with target_source vectors"
    )
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    hp = config["train"]
    setup_logging(config, "11_unet_train")
    out = experiment_dir(config)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    (out / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    torch.manual_seed(hp["seed"])
    np.random.seed(hp["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "none": None}[hp["amp"]] if device.type == "cuda" else None
    torch.backends.cudnn.benchmark = True
    name = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    logger.info(f"device {device} ({name}), amp {amp_dtype}")

    chips = pd.read_csv(out / "chips.csv", keep_default_na=False)
    norm = load_norm_stats(out / "norm_stats.json", target_kind(config))
    factor = load_wind_factor(out / "wind_factor.json")
    inputs = input_indices(config)
    train_files = chips.loc[chips["split"] == "train", "file"].tolist()
    val_files = chips.loc[chips["split"] == "val", "file"].tolist()
    assert train_files and val_files, "train and val splits must both have chips"
    train_data = loader(train_files, norm, config, factor, True, args.workers)
    val_data = loader(val_files, norm, config, factor, False, args.workers)
    logger.info(
        f"train {len(train_files)} chips, val {len(val_files)} chips, batch {hp['batch_size']}, "
        f"{len(inputs)} inputs, target {target_kind(config)} from {target_source(config)}"
    )

    model = (
        UNet(in_channels=len(inputs), out_channels=2, **config["model"])
        .to(device)
        .to(memory_format=torch.channels_last)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=hp["lr_factor"], patience=hp["lr_patience"]
    )
    loss_fn = DriftLoss(hp["div_weight"], hp["div_quantile"], hp["div_min_frac"])
    logger.info(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    start, best_val, best_train, stale, history = 0, float("inf"), float("inf"), 0, []
    if args.resume and (ckpt_dir / "last.pt").is_file():
        state = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start, best_val, best_train, stale = (
            state["epoch"] + 1,
            state["best_val"],
            state["best_train"],
            state["stale"],
        )
        history = pd.read_csv(out / "history.csv").to_dict("records")[:start]
        logger.info(f"resumed at epoch {start}, best val {best_val:.5f}")

    for epoch in range(start, hp["epochs"]):
        tic = time.time()
        lr = optimizer.param_groups[0]["lr"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train_terms = run_epoch(
            model, train_data, loss_fn, device, amp_dtype, optimizer, args.max_steps
        )
        val_terms = run_epoch(model, val_data, loss_fn, device, amp_dtype, None, args.max_steps)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_terms.items()}}
        row |= {f"val_{k}": v for k, v in val_terms.items()}
        row["lr"] = lr
        row["gpu_mem_gb"] = (
            round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0
        )
        row["seconds"] = round(time.time() - tic, 1)
        if hp["lr_factor"] < 1:
            scheduler.step(val_terms["loss"])
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "config": config,
        }
        if train_terms["loss"] < best_train:
            best_train = train_terms["loss"]
            torch.save(state, ckpt_dir / "best_train.pt")
        if val_terms["loss"] < best_val:
            best_val, stale = val_terms["loss"], 0
            torch.save(state, ckpt_dir / "best_val.pt")
        else:
            stale += 1
        torch.save(
            state | {"best_val": best_val, "best_train": best_train, "stale": stale},
            ckpt_dir / "last.pt",
        )
        logger.info(
            f"epoch {epoch:3d}  train {train_terms['loss']:.5f} (mse {train_terms['mse']:.5f})  "
            f"val {val_terms['loss']:.5f} (mse {val_terms['mse']:.5f})  best {best_val:.5f}  "
            f"stale {stale}  lr {lr:.1e}  {row['gpu_mem_gb']:.1f} GB  {row['seconds']:.0f} s"
        )
        if stale >= hp["patience"]:
            logger.info(f"early stop: no validation improvement in {stale} epochs")
            break


if __name__ == "__main__":
    main()
