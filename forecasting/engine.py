"""A reusable optimizer step, checkpoint round-trip and device timing helpers."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from .data import ForecastBatch
from .losses import forecasting_loss
from .models import ForecastModel, ModelConfig, build_model


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def train_one_batch(model: ForecastModel, batch: ForecastBatch,
                    optimizer: torch.optim.Optimizer, max_grad_norm: float = 1.0,
                    verify_update: bool = False) -> dict:
    """Perform ONE update. B can later supply batches from a training DataLoader."""
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    batch.validate()
    device = next(model.parameters()).device
    batch = batch.to(device)
    previous = [p.detach().clone() for p in model.parameters()] if verify_update else []
    model.train()  # Normal dropout is enabled during optimization.
    synchronize(device)
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    output = model(batch.x)
    loss = forecasting_loss(model.kind, output, batch.y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss; optimizer step was not executed")
    loss.backward()  # Chain rule: head -> encoder -> patch embedding.
    parameters = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise FloatingPointError("Missing/nonfinite gradients; optimizer step was not executed")
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm,
                                                  error_if_nonfinite=True)
    optimizer.step()
    synchronize(device)
    report = {
        "loss": loss.item(),
        "gradient_norm_before_clipping": gradient_norm.item(),
        "optimizer_step_seconds": perf_counter() - start,
    }
    if verify_update:
        with torch.no_grad():
            update_squared = sum((p - old).square().sum().item()
                                 for p, old in zip(model.parameters(), previous))
        if not update_squared > 0:
            raise AssertionError("No model parameters changed after the optimizer step")
        report["parameter_update_l2"] = update_squared ** 0.5
    return report


def save_checkpoint(path: Path, model: ForecastModel,
                    optimizer: torch.optim.Optimizer, seed: int,
                    batch: ForecastBatch, training_config: dict) -> None:
    # Plain dictionaries/tensors allow safe weights_only loading without custom classes.
    torch.save({
        "kind": model.kind,
        "model_config": asdict(model.config),
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "seed": seed,
        "completed_optimizer_steps": 1,
        "target_scaler": asdict(batch.target_scaler),
        "training_config": training_config,
        "status": "one_batch_smoke_not_a_trained_forecaster",
    }, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[ForecastModel, dict]:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = build_model(saved["kind"], ModelConfig(**saved["model_config"])).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved
