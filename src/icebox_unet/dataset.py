"""PyTorch dataset over the chip GeoTIFFs."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from icebox_unet.data import preprocess, read_chip, target_field, vector_drift


class ChipDataset(Dataset):
    """Normalised inputs and targets of a list of chips.

    Inputs are normalised with the training statistics and missing values set to 0 (the mean).
    The target is the drift or, with `target="wind_residual"`, drift minus a x wind; it is
    normalised too, and the mask marks finite target pixels.
    """

    def __init__(
        self,
        files: list[Path],
        norm: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        sar_db_bounds: dict[str, list[float]],
        inputs: list[int] | None = None,
        target: str = "drift",
        wind_factor: tuple[float, float] = (0.0, 0.0),
        source: str = "field",
    ) -> None:
        """Keep the chip list and the statistics."""
        self.files = [Path(f) for f in files]
        self.x_mean, self.x_std, self.y_mean, self.y_std = norm
        self.sar_db_bounds = sar_db_bounds
        self.inputs = inputs if inputs is not None else list(range(len(self.x_mean)))
        self.target = target
        self.wind_factor = wind_factor
        self.source = source

    def __len__(self) -> int:
        """Number of chips."""
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        """One chip."""
        x, y = preprocess(read_chip(self.files[i]), self.sar_db_bounds)
        if self.source == "vectors":
            y = vector_drift(self.files[i], y.shape[1:])
        y = target_field(x, y, self.target, self.wind_factor)
        x = np.nan_to_num((x - self.x_mean) / self.x_std, nan=0.0, posinf=0.0, neginf=0.0)[
            self.inputs
        ]
        mask = np.isfinite(y).all(axis=0, keepdims=True)
        y = np.where(mask, (y - self.y_mean) / self.y_std, 0.0).astype("float32")
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "mask": torch.from_numpy(mask),
            "index": i,
        }
