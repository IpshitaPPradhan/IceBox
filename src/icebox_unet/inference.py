"""A trained experiment ready to forecast one chip at a time."""

import json
from pathlib import Path

import numpy as np
import torch

from icebox_unet.data import (
    drift_from_target,
    input_indices,
    load_norm_stats,
    load_wind_factor,
    target_kind,
)
from icebox_unet.model import UNet


class TrainedModel:

    def __init__(self, exp: Path, device: torch.device, checkpoint: str = "best_val") -> None:
        """Load the model."""
        cfg = json.loads((exp / "config_used.json").read_text(encoding="utf-8"))
        self.kind = target_kind(cfg)
        self.inputs = input_indices(cfg)
        self.norm = load_norm_stats(exp / "norm_stats.json", self.kind)
        self.wind_factor = load_wind_factor(exp / "wind_factor.json")
        state = torch.load(
            exp / "checkpoints" / f"{checkpoint}.pt", map_location=device, weights_only=False
        )
        self.model = UNet(in_channels=len(self.inputs), out_channels=2, **state["config"]["model"])
        self.model.load_state_dict(state["model"])
        self.model = self.model.to(device).eval()
        self.device = device

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Drift (2, H, W) in m/s from physical inputs (7, H, W) as returned by `preprocess`."""
        x_mean, x_std, y_mean, y_std = self.norm
        xn = np.nan_to_num((x - x_mean) / x_std, nan=0.0, posinf=0.0, neginf=0.0)[self.inputs]
        with (
            torch.no_grad(),
            torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ),
        ):
            pred = self.model(torch.from_numpy(xn[None].astype("float32")).to(self.device))
        pred = pred.float().cpu().numpy()[0]
        return drift_from_target(x, pred * y_std + y_mean, self.kind, self.wind_factor)
