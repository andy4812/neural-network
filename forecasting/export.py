"""Prediction and the shared, original-scale CSV contract for owner B."""

import csv
from pathlib import Path
from statistics import NormalDist

import torch
from torch import Tensor

from .data import ForecastBatch, TargetScaler
from .models import ForecastModel


PREDICTION_FIELDS = (
    "method", "run_id", "seed", "member_seeds", "origin_id", "origin_time",
    "target_time", "horizon", "y_true", "q05", "q50", "q95",
)
MEMBER_FIELDS = ("run_id", "seed", "origin_id", "horizon", "mean", "variance")


@torch.inference_mode()
def predict_original(model: ForecastModel, x: Tensor,
                     scaler: TargetScaler) -> dict[str, Tensor]:
    model.eval()  # Disable ordinary dropout; this is NOT MC dropout.
    device = next(model.parameters()).device
    output = model(x.to(device))
    if model.kind == "quantile":
        return {"quantiles": scaler.inverse(output["quantiles"]).cpu()}
    mean = scaler.inverse(output["mean"])
    variance = scaler.inverse_variance(output["variance"])
    normal = NormalDist()
    multipliers = mean.new_tensor([normal.inv_cdf(p) for p in (0.05, 0.5, 0.95)])
    quantiles = mean.unsqueeze(-1) + variance.sqrt().unsqueeze(-1) * multipliers
    return {"quantiles": quantiles.cpu(), "mean": mean.cpu(), "variance": variance.cpu()}


def export_predictions(path: Path, batch: ForecastBatch, prediction: dict[str, Tensor],
                       method: str, run_id: str, seed: int) -> int:
    batch.validate()
    q = prediction["quantiles"].detach().cpu()
    target = batch.y_raw.detach().cpu()
    if q.shape != (*target.shape, 3) or not torch.isfinite(q).all():
        raise ValueError("Prediction must be finite [B,H,3] quantiles in original units")
    if not ((q[..., 0] <= q[..., 1]) & (q[..., 1] <= q[..., 2])).all():
        raise ValueError("Exported quantiles are not ordered")
    gaussian_member = method == "gaussian"
    if gaussian_member:
        mean, variance = prediction["mean"], prediction["variance"]
        if mean.shape != target.shape or variance.shape != target.shape:
            raise ValueError("Gaussian member shapes do not match target")
        if not torch.isfinite(mean).all() or not torch.isfinite(variance).all() or not (variance > 0).all():
            raise ValueError("Gaussian member statistics are invalid")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for i, origin_id in enumerate(batch.origin_ids):
            for j in range(target.shape[1]):
                writer.writerow({
                    "method": method, "run_id": run_id, "seed": seed, "member_seeds": "",
                    "origin_id": origin_id,
                    "origin_time": batch.origin_times[i].isoformat(sep=" "),
                    "target_time": batch.target_times[i][j].isoformat(sep=" "),
                    "horizon": j + 1, "y_true": target[i, j].item(),
                    "q05": q[i, j, 0].item(), "q50": q[i, j, 1].item(),
                    "q95": q[i, j, 2].item(),
                })
                rows += 1
    if gaussian_member:
        with path.with_name(path.stem + "_members.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MEMBER_FIELDS)
            writer.writeheader()
            for i, origin_id in enumerate(batch.origin_ids):
                for j in range(target.shape[1]):
                    writer.writerow({"run_id": run_id, "seed": seed,
                                     "origin_id": origin_id, "horizon": j + 1,
                                     "mean": mean[i, j].item(), "variance": variance[i, j].item()})
    return rows
