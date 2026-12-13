"""One real ETTh1 batch update for EACH method, then validation-batch export."""

import argparse
import json
import platform
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from forecasting.data import ETTh1Data, download_etth1
from forecasting.engine import load_checkpoint, save_checkpoint, synchronize, train_one_batch
from forecasting.export import export_predictions, predict_original
from forecasting.models import ModelConfig, build_model


ROOT = Path(__file__).resolve().parent


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "ETTh1.csv")
    parser.add_argument("--download", action="store_true", help="Download ETTh1 only if absent")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, help="New or empty output directory")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0 or args.seed < 0:
        parser.error("batch-size/cpu-threads must be positive and seed nonnegative")
    torch.set_num_threads(args.cpu_threads)
    device = select_device(args.device)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_config = ModelConfig(**config["model"])
    if model_config.n_features != 7:
        parser.error("The bundled ETTh1 adapter requires n_features=7")
    if args.download:
        download_etth1(args.csv)
    if not args.csv.exists():
        parser.error(f"Missing dataset {args.csv}. Use --download or --csv LOCAL_FILE")
    data = ETTh1Data(args.csv)
    train_batch = data.make_batch("train", args.batch_size, model_config.input_length,
                                 model_config.horizon)
    validation_batch = data.make_batch("validation", args.batch_size, model_config.input_length,
                                      model_config.horizon)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or ROOT / "runs" / f"smoke_{stamp}_s{args.seed}"
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_manifest = data.manifest()
    (output_dir / "data_manifest.json").write_text(json.dumps(data_manifest, indent=2), encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {
        "status": "smoke_only_not_final_experiment_results",
        "dataset": "ETTh1", "seed": args.seed, "batch_size": args.batch_size,
        "device": str(device), "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "model_config": asdict(model_config),
        "training_split": "train", "prediction_split": "validation",
        "test_data_used": False, "optimizer_steps_per_model": 1,
        "x_shape": list(train_batch.x.shape), "y_shape": list(train_batch.y.shape),
        "first_training_origin": train_batch.origin_times[0].isoformat(sep=" "),
        "first_validation_origin": validation_batch.origin_times[0].isoformat(sep=" "),
        "models": {},
    }
    settings = config["optimizer"]
    for kind in ("quantile", "gaussian"):
        # Same architecture/config, SEPARATE model objects and independently optimized weights.
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        model = build_model(kind, model_config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                     weight_decay=settings["weight_decay"])
        report = train_one_batch(model, train_batch, optimizer,
                                 settings["max_grad_norm"], verify_update=True)
        # Prediction uses EVAL mode and observed validation history, never future labels.
        predict_original(model, validation_batch.x, validation_batch.target_scaler)  # Warm up.
        synchronize(device)
        start = perf_counter()
        prediction = predict_original(model, validation_batch.x, validation_batch.target_scaler)
        synchronize(device)
        report["prediction_batch_seconds_including_transfer_and_inverse_scaling"] = perf_counter() - start
        report["output_shapes"] = {k: list(v.shape) for k, v in prediction.items()}
        report["parameter_count"] = sum(p.numel() for p in model.parameters())
        report["exported_rows"] = export_predictions(
            output_dir / f"{kind}_predictions.csv", validation_batch, prediction,
            kind, f"SMOKE_{kind}_s{args.seed}", args.seed,
        )
        checkpoint = output_dir / f"{kind}_one_step.pt"
        save_checkpoint(checkpoint, model, optimizer, args.seed, train_batch, config)
        restored, _ = load_checkpoint(checkpoint, device)
        restored_prediction = predict_original(restored, validation_batch.x,
                                                validation_batch.target_scaler)
        for key in prediction:
            torch.testing.assert_close(restored_prediction[key], prediction[key], atol=1e-5, rtol=1e-5)
        report["checkpoint_round_trip_passed"] = True
        summary["models"][kind] = report
        print(f"{kind}: loss={report['loss']:.6f}, "
              f"update_L2={report['parameter_update_l2']:.6f}, "
              f"rows={report['exported_rows']}, checkpoint OK")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Artifacts: {output_dir.resolve()}")
    print("ONE optimizer step per model only. These predictions are NOT final research results.")


if __name__ == "__main__":
    main()
