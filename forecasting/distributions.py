"""Gaussian mixture quantiles; no moment-matched Gaussian approximation."""

from statistics import NormalDist

import numpy as np
import torch
from torch import Tensor


LEVELS = (.05, .5, .95)
NORMAL_Z = tuple(NormalDist().inv_cdf(p) for p in LEVELS)


def gaussian_quantiles(mean: Tensor, variance: Tensor) -> Tensor:
    return mean.unsqueeze(-1) + variance.sqrt().unsqueeze(-1) * mean.new_tensor(NORMAL_Z)


def mixture_moments(means: np.ndarray, variances: np.ndarray) -> dict[str, np.ndarray]:
    means, variances = np.asarray(means, dtype=np.float64), np.asarray(variances, dtype=np.float64)
    if means.shape != variances.shape or means.ndim < 1 or means.shape[0] == 0:
        raise ValueError("Expected matching [members,...] arrays")
    if not np.isfinite(means).all() or not np.isfinite(variances).all() or not (variances > 0).all():
        raise ValueError("Mixture means/variances must be finite, with positive variance")
    mean = means.mean(axis=0)
    within = variances.mean(axis=0)
    between = ((means - mean) ** 2).mean(axis=0)  # Denominator M, NOT M-1.
    return {"mean": mean, "within_variance": within, "between_variance": between,
            "variance": within + between}


def mixture_quantiles(means: np.ndarray, variances: np.ndarray,
                      levels: tuple[float, ...] = LEVELS, iterations: int = 48) -> np.ndarray:
    """Input [M,N,H], output [N,H,Q]; equal weights and float64 CDF bisection."""
    moments = mixture_moments(means, variances)  # Validate shapes and numerical inputs.
    if not levels or any(not 0 < p < 1 for p in levels) or iterations < 1:
        raise ValueError("Require interior quantile levels and positive iteration count")
    mu = torch.as_tensor(np.asarray(means, dtype=np.float64))
    std = torch.as_tensor(np.asarray(variances, dtype=np.float64)).sqrt()
    results = []
    for p in levels:
        component_quantiles = mu + std * NormalDist().inv_cdf(p)
        low = component_quantiles.min(dim=0).values
        high = component_quantiles.max(dim=0).values
        # A mixture quantile lies between its component quantiles at the SAME p.
        for _ in range(iterations):
            middle = (low + high) * .5
            cdf = torch.special.ndtr((middle.unsqueeze(0) - mu) / std).mean(dim=0)
            low = torch.where(cdf < p, middle, low)
            high = torch.where(cdf < p, high, middle)
        results.append(((low + high) * .5).numpy())
    result = np.stack(results, axis=-1)
    if result.shape[:-1] != moments["mean"].shape:
        raise AssertionError("Unexpected mixture output shape")
    return result
