"""Matched-budget anchor experiment; keep proposal_v1's frozen trainer untouched.

The optimizer, sampler and validation calls intentionally follow the original
training order. The absolute control is checked against the archived G_s0/3/6
validation predictions before any new test evaluation.
"""

import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .anchor import build_anchor_model, load_anchor_checkpoint, state_hash
from .artifacts import write_json
from .engine import synchronize
from .losses import forecasting_loss
from .metrics import interval_scores
from .models import ModelConfig
from .training import predict_dataset, seed_everything
from .windows import WindowDataset


def fit_anchor(variant: str, seed: int, data, base_config: dict,
                run_dir: Path, device: torch.device) -> dict:
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    write_json(run_dir/"status.json", {"status": "running", "variant": variant, "seed": seed})
    settings, config = base_config["training"], ModelConfig(**base_config["model"])
    seed_everything(seed, settings["deterministic_algorithms"])
    model = build_anchor_model(variant, config).to(device)
    initial_hash = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    train = WindowDataset(data, "train", config.input_length, config.horizon, base_config["data"]["stride"])
    validation = WindowDataset(data, "validation", config.input_length, config.horizon,
                               base_config["data"]["stride"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=settings["batch_size"], shuffle=settings["shuffle_train_windows"],
                        generator=generator, num_workers=0, drop_last=False)
    y_val = validation.raw_targets()
    best_score, best_epoch, stale, steps = float("inf"), 0, 0, 0
    history = []
    start_fit = perf_counter()
    fields = ["epoch", "train_objective", "validation_interval_score", "best_so_far",
              "gradient_norm_mean", "training_seconds", "validation_seconds"]
    try:
        with (run_dir/"history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for epoch in range(1, settings["max_epochs"]+1):
                model.train()
                synchronize(device)
                start_epoch = perf_counter()
                loss_sum, norm_sum, samples = 0., 0., 0
                for batch in loader:
                    x, y = batch["x"].to(device), batch["y"].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = forecasting_loss("gaussian", model(x), y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training loss")
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"],
                                                         error_if_nonfinite=True)
                    optimizer.step()
                    loss_sum += loss.item()*len(x)
                    samples += len(x)
                    norm_sum += norm.item()
                    steps += 1
                synchronize(device)
                training_seconds = perf_counter()-start_epoch
                val_start = perf_counter()
                prediction = predict_dataset(model, validation, settings["batch_size"])
                score = float(interval_scores(y_val, prediction["quantiles"]).mean())
                if not np.isfinite(score):
                    raise FloatingPointError("Nonfinite validation score")
                if score < best_score-settings["min_improvement"]:
                    best_score, best_epoch, stale = score, epoch, 0
                    checkpoint = {
                        "variant": variant, "kind": "gaussian", "seed": seed,
                        "model_config": asdict(config), "state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                        "completed_optimizer_steps": steps, "validation_interval_score": score,
                        "initial_state_sha256": initial_hash,
                        "target_scaler": asdict(data.target_scaler),
                        "feature_mean": data.mean.tolist(), "feature_std": data.std.tolist(),
                        "data_sha256": data.manifest()["sha256"], "training_config": base_config,
                        "status": "post_test_exploratory_validation_selected",
                    }
                    temporary = run_dir/"best.pt.part"
                    torch.save(checkpoint, temporary)
                    temporary.replace(run_dir/"best.pt")
                else:
                    stale += 1
                row = {"epoch": epoch, "train_objective": loss_sum/samples,
                       "validation_interval_score": score, "best_so_far": best_score,
                       "gradient_norm_mean": norm_sum/len(loader), "training_seconds": training_seconds,
                       "validation_seconds": perf_counter()-val_start}
                history.append(row)
                writer.writerow(row)
                handle.flush()
                print(f"{variant} s{seed} epoch={epoch:02d} val_IS={score:.4f} "
                      f"best={best_score:.4f} stale={stale}", flush=True)
                if stale >= settings["patience"]:
                    break
        synchronize(device)
        fit_wall = perf_counter()-start_fit
        best, _ = load_anchor_checkpoint(run_dir/"best.pt", device)
        validation_prediction = predict_dataset(best, validation, settings["batch_size"])
        restored = interval_scores(y_val, validation_prediction["quantiles"]).mean()
        np.testing.assert_allclose(restored, best_score, rtol=1e-6, atol=1e-5)
        np.savez_compressed(run_dir/"validation_predictions.npz", **validation_prediction)
        result = {"status": "complete", "variant": variant, "seed": seed,
                  "initial_state_sha256": initial_hash, "epochs_run": len(history), "best_epoch": best_epoch,
                  "best_validation_interval_score": best_score, "total_optimizer_steps": steps,
                  "parameter_count": sum(p.numel() for p in model.parameters()),
                  "training_seconds": sum(r["training_seconds"] for r in history),
                  "fit_wall_seconds_including_validation": fit_wall,
                  "checkpoint_round_trip_passed": True, "new_test_used_for_selection": False}
        write_json(run_dir/"status.json", result)
        return result
    except Exception as error:
        write_json(run_dir/"status.json", {"status": "failed", "variant": variant,
                                           "seed": seed, "error": repr(error)})
        raise
