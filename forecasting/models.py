"""Shared encoder architecture, independently trained probabilistic heads."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    input_length: int = 96
    n_features: int = 7
    horizon: int = 96
    patch_length: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    variance_floor: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("input_length", "n_features", "horizon", "patch_length",
                     "d_model", "n_heads", "n_layers", "dim_feedforward"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.input_length % self.patch_length:
            raise ValueError("input_length must be divisible by patch_length")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0 <= self.dropout < 1 or not self.variance_floor > 0:
            raise ValueError("Require 0 <= dropout < 1 and variance_floor > 0")


class PatchTransformerBackbone(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.n_patches = config.input_length // config.patch_length
        patch_dim = config.patch_length * config.n_features
        self.patch_projection = nn.Linear(patch_dim, config.d_model)
        self.position = nn.Parameter(torch.empty(1, self.n_patches, config.d_model))
        nn.init.normal_(self.position, std=0.02)
        # Construct layers separately: do not clone one initialization into all layers.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,  # Input and output: [batch, tokens, d_model].
                norm_first=True,   # Pre-LN residual blocks.
            )
            for _ in range(config.n_layers)
        ])
        self.output_dim = self.n_patches * config.d_model

    def patchify(self, x: Tensor) -> Tensor:
        expected = (self.config.input_length, self.config.n_features)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"Expected [B,{expected[0]},{expected[1]}], got {tuple(x.shape)}")
        # x is [B, time, features]. Preserve time-then-channel order within each patch.
        return x.reshape(x.shape[0], self.n_patches, -1)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.patch_projection(self.patchify(x)) + self.position
        # No future targets enter the encoder, so historical patches need no causal mask.
        for layer in self.layers:
            tokens = layer(tokens)
        return tokens.flatten(start_dim=1)  # [B, 6*64] by default.


class QuantileTransformer(nn.Module):
    kind = "quantile"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.backbone = PatchTransformerBackbone(config)
        self.head = nn.Linear(self.backbone.output_dim, config.horizon * 3)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        raw = self.head(self.backbone(x)).reshape(x.shape[0], self.config.horizon, 3)
        center, lower_gap, upper_gap = raw.unbind(dim=-1)
        quantiles = torch.stack((
            center - F.softplus(lower_gap),
            center,
            center + F.softplus(upper_gap),
        ), dim=-1)
        return {"quantiles": quantiles}  # [B, H, 3], order: .05, .50, .95.


class GaussianTransformer(nn.Module):
    kind = "gaussian"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.backbone = PatchTransformerBackbone(config)
        self.head = nn.Linear(self.backbone.output_dim, config.horizon * 2)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        raw = self.head(self.backbone(x)).reshape(x.shape[0], self.config.horizon, 2)
        mean, raw_variance = raw.unbind(dim=-1)
        variance = F.softplus(raw_variance) + self.config.variance_floor
        return {"mean": mean, "variance": variance}  # Both [B, H]; NOT stddev.


ForecastModel = QuantileTransformer | GaussianTransformer


def build_model(kind: str, config: ModelConfig) -> ForecastModel:
    if kind == "quantile":
        return QuantileTransformer(config)
    if kind == "gaussian":
        return GaussianTransformer(config)
    raise ValueError(f"Unknown model kind: {kind}")
