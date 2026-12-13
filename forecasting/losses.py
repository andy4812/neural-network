"""Losses are averaged over batches, horizons, and (for pinball) quantiles."""

import torch
from torch import Tensor


QUANTILE_LEVELS = (0.05, 0.50, 0.95)


def pinball_loss(prediction: Tensor, target: Tensor,
                 levels: tuple[float, ...] = QUANTILE_LEVELS) -> Tensor:
    if prediction.shape != (*target.shape, len(levels)):
        raise ValueError("Expected prediction [B,H,Q] and target [B,H]")
    if not levels or any(not 0 < level < 1 for level in levels):
        raise ValueError("Quantile levels must lie strictly between 0 and 1")
    tau = prediction.new_tensor(levels)
    residual = target.unsqueeze(-1) - prediction
    return torch.maximum(tau * residual, (tau - 1) * residual).mean()


def gaussian_nll(mean: Tensor, variance: Tensor, target: Tensor) -> Tensor:
    if mean.shape != target.shape or variance.shape != target.shape:
        raise ValueError("Mean, variance and target must have identical [B,H] shapes")
    if not torch.isfinite(variance).all() or not (variance > 0).all():
        raise ValueError("Gaussian variance must be finite and strictly positive")
    # The additive constant 0.5*log(2*pi) is omitted, as allowed for training.
    return (0.5 * variance.log() + (target - mean).square() / (2 * variance)).mean()


def forecasting_loss(kind: str, output: dict[str, Tensor], target: Tensor) -> Tensor:
    if kind == "quantile":
        return pinball_loss(output["quantiles"], target)
    if kind == "gaussian":
        return gaussian_nll(output["mean"], output["variance"], target)
    raise ValueError(f"Unknown model kind: {kind}")
