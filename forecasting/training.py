"""Full training and validation-selected checkpoints. Test labels are never read here."""

import csv
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .artifacts import write_json
from .data import ETTh1Data
from .engine import load_checkpoint, synchronize
from .export import predict_original
from .losses import forecasting_loss
from .metrics import interval_scores
from .models import ModelConfig, build_model
from .windows import WindowDataset


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)


@torch.inference_mode()
def predict_dataset(model, dataset: WindowDataset, batch_size: int) -> dict[str, np.ndarray]:
    arrays: dict[str, list] = {"origin_id": []}
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        prediction = predict_original(model, batch["x"], dataset.data.target_scaler)
        arrays["origin_id"].append(batch["origin_id"].numpy())
        for key, value in prediction.items():
            arrays.setdefault(key, []).append(value.numpy())
    result = {key: np.concatenate(value, axis=0) for key, value in arrays.items()}
    if not np.array_equal(result["origin_id"], dataset.origins):
        raise AssertionError("Prediction origins differ from the common evaluation set")
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("Nonfinite prediction")
    return result


def fit_model(kind: str, seed: int, data: ETTh1Data, config: dict,
               run_dir: Path, device: torch.device) -> dict:
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite training run {run_dir}")
    run_dir.mkdir(parents=True)
    write_json(run_dir/"status.json", {"status": "running", "kind": kind, "seed": seed})
    settings = config["training"]
    model_config = ModelConfig(**config["model"])
    seed_everything(seed, settings["deterministic_algorithms"])
    model = build_model(kind, model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    train = WindowDataset(data, "train", model_config.input_length, model_config.horizon,
                          config["data"]["stride"])
    validation = WindowDataset(data, "validation", model_config.input_length, model_config.horizon,
                               config["data"]["stride"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=settings["batch_size"],
                        shuffle=settings["shuffle_train_windows"], generator=generator,
                        num_workers=0, drop_last=False)
    truth_validation = validation.raw_targets()
    best_score, best_epoch, stale, optimizer_steps = float("inf"), 0, 0, 0
    history = []
    start_fit = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_fields = ["epoch", "train_objective", "validation_interval_score", "best_so_far",
                  "gradient_norm_mean", "training_seconds", "validation_seconds"]
    try:
        with (run_dir/"history.csv").open("w", newline="", encoding="utf-8") as log:
            writer = csv.DictWriter(log, fieldnames=log_fields)
            writer.writeheader()
            for epoch in range(1, settings["max_epochs"] + 1):
                model.train()
                synchronize(device)
                epoch_start = perf_counter()
                total_loss, samples, gradient_norm_sum = 0., 0, 0.
                for batch in loader:
                    x, y = batch["x"].to(device), batch["y"].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = forecasting_loss(kind, model(x), y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {kind} loss in epoch {epoch}")
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), settings["max_grad_norm"], error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += loss.item() * len(x)
                    samples += len(x)
                    gradient_norm_sum += norm.item()
                    optimizer_steps += 1
                synchronize(device)
                training_seconds = perf_counter() - epoch_start
                val_start = perf_counter()
                prediction = predict_dataset(model, validation, settings["batch_size"])
                score = float(interval_scores(truth_validation, prediction["quantiles"]).mean())
                if not np.isfinite(score):
                    raise FloatingPointError("Nonfinite validation interval score")
                improved = score < best_score - settings["min_improvement"]
                if improved:
                    best_score, best_epoch, stale = score, epoch, 0
                    # Only validation scores decide whether a checkpoint is saved.
                    checkpoint = {
                        "kind": kind, "model_config": asdict(model_config),
                        "state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "seed": seed, "epoch": epoch, "completed_optimizer_steps": optimizer_steps,
                        "validation_interval_score": score, "target_scaler": asdict(data.target_scaler),
                        "feature_mean": data.mean.tolist(), "feature_std": data.std.tolist(),
                        "data_sha256": data.manifest()["sha256"], "training_config": config,
                        "status": "validation_selected_full_training_checkpoint",
                    }
                    temporary = run_dir/"best.pt.part"
                    torch.save(checkpoint, temporary)
                    temporary.replace(run_dir/"best.pt")
                else:
                    stale += 1
                row = {"epoch": epoch, "train_objective": total_loss/samples,
                       "validation_interval_score": score, "best_so_far": best_score,
                       "gradient_norm_mean": gradient_norm_sum/len(loader),
                       "training_seconds": training_seconds,
                       "validation_seconds": perf_counter()-val_start}
                history.append(row)
                writer.writerow(row)
                log.flush()
                print(f"{kind} seed={seed} epoch={epoch:02d} "
                      f"loss={row['train_objective']:.4f} val_IS={score:.4f} "
                      f"best={best_score:.4f} stale={stale}", flush=True)
                if stale >= settings["patience"]:
                    break
        synchronize(device)
        fit_wall = perf_counter()-start_fit
        best, _ = load_checkpoint(run_dir/"best.pt", device)
        validation_predictions = predict_dataset(best, validation, settings["batch_size"])
        restored_score = float(interval_scores(truth_validation,
                                                validation_predictions["quantiles"]).mean())
        if not np.isclose(restored_score, best_score, rtol=1e-6, atol=1e-5):
            raise AssertionError("Restored checkpoint does not reproduce selected validation score")
        np.savez_compressed(run_dir/"validation_predictions.npz", **validation_predictions)
        result = {
            "status": "complete", "kind": kind, "seed": seed,
            "epochs_run": len(history), "best_epoch": best_epoch,
            "best_validation_interval_score": best_score,
            "total_optimizer_steps": optimizer_steps,
            "checkpoint_optimizer_steps": best_epoch * len(loader),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "training_samples_per_epoch": len(train), "validation_origins": len(validation),
            "training_seconds": sum(row["training_seconds"] for row in history),
            "fit_wall_seconds_including_validation_and_checkpoint_io": fit_wall,
            "peak_cuda_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                           if device.type == "cuda" else None),
            "checkpoint_round_trip_passed": True,
            "test_used_for_selection": False,
        }
        write_json(run_dir/"status.json", result)
        return result
    except Exception as error:
        write_json(run_dir/"status.json", {"status": "failed", "kind": kind, "seed": seed,
                                           "error": repr(error), "completed_epochs": len(history)})
        raise
