"""Training loss: MSE plus an L1 penalty on divergence where the target divergence is strongest."""

import torch
import torch.nn.functional as F


def divergence(field: torch.Tensor) -> torch.Tensor:
    """du/dx + dv/dy by central differences with unit spacing, edges padded by replication.

    v is positive down the image rows, so dv/dy is taken along the row axis.
    """
    u = F.pad(field[:, 0:1], (1, 1, 0, 0), mode="replicate")
    v = F.pad(field[:, 1:2], (0, 0, 1, 1), mode="replicate")
    return 0.5 * (u[..., :, 2:] - u[..., :, :-2]) + 0.5 * (v[..., 2:, :] - v[..., :-2, :])


def strong_divergence_mask(
    div_target: torch.Tensor, valid: torch.Tensor, quantile: float, min_frac: float
) -> torch.Tensor:
    """Per-sample mask of pixels whose |target divergence| is at or above a quantile.

    A sample whose mask covers less than `min_frac` of its valid pixels uses all valid pixels.
    """
    magnitude = div_target.detach().float().abs()
    masks = []
    for mag, ok in zip(magnitude, valid, strict=True):
        values = mag[ok & torch.isfinite(mag)]
        if values.numel() == 0:
            masks.append(torch.zeros_like(ok))
            continue
        # torch.quantile refuses large inputs; same linear interpolation from two order statistics
        position = quantile * (values.numel() - 1)
        low, frac = int(position), position - int(position)
        threshold = values.kthvalue(low + 1).values
        if frac > 0:
            threshold = threshold + frac * (values.kthvalue(low + 2).values - threshold)
        mask = ok & (mag >= threshold)
        if mask.sum() < min_frac * ok.sum():
            mask = ok
        masks.append(mask)
    return torch.stack(masks)


class DriftLoss(torch.nn.Module):
    """MSE over valid pixels plus `div_weight` times the masked L1 divergence error."""

    def __init__(
        self, div_weight: float = 10.0, quantile: float = 0.9, min_frac: float = 0.001
    ) -> None:
        """Store the weights."""
        super().__init__()
        self.div_weight = div_weight
        self.quantile = quantile
        self.min_frac = min_frac

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Loss terms."""
        pred = pred.float()
        weight = valid.expand_as(pred).float()
        mse = ((pred - target) ** 2 * weight).sum() / weight.sum().clamp_min(1.0)
        if self.div_weight == 0:
            return {"loss": mse, "mse": mse, "div": torch.zeros_like(mse)}
        div_pred, div_target = divergence(pred), divergence(target)
        mask = strong_divergence_mask(div_target, valid, self.quantile, self.min_frac).float()
        div = ((div_pred - div_target).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        return {"loss": mse + self.div_weight * div, "mse": mse, "div": div}
