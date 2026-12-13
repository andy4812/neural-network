"""Parameter-free last-observation anchoring of the existing Gaussian Transformer.

Inspired by last-value subtraction/restoration (e.g. NLinear); we center only
the observed OT channel and keep the original Transformer and Gaussian head.
"""

import hashlib
from pathlib import Path

import torch
from torch import Tensor

from .models import GaussianTransformer, ModelConfig


VARIANTS = ("absolute", "output_anchor", "relative_anchor")


class AnchoredGaussianTransformer(GaussianTransformer):
    def __init__(self, config: ModelConfig, variant: str):
        if variant not in ("output_anchor", "relative_anchor"):
            raise ValueError(f"Unknown anchored variant {variant}")
        super().__init__(config)
        self.variant = variant  # No new parameters and no extra random initialization.

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        # ETTh1 feature order ends in OT. This reference contains no future labels.
        last = x[:, -1, -1:].detach()  # [B,1], same normalized units as training y.
        inputs = x
        if self.variant == "relative_anchor":
            inputs = x.clone()
            inputs[:, :, -1] = x[:, :, -1] - last
        output = super().forward(inputs)
        # NLL against absolute standardized y is algebraically the same as fitting
        # delta = y-last with this unchanged predicted variance.
        return {"mean": last + output["mean"], "variance": output["variance"]}


def build_anchor_model(variant: str, config: ModelConfig) -> GaussianTransformer:
    if variant == "absolute":
        return GaussianTransformer(config)
    return AnchoredGaussianTransformer(config, variant)


def state_hash(model) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_anchor_checkpoint(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_anchor_model(checkpoint["variant"], ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
