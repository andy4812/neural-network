"""Execute the proposal: audited ETTh1, full multi-seed fitting, then frozen test evaluation."""

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

from forecasting.artifacts import training_source_hashes, write_csv, write_json
from forecasting.data import ETTh1Data, download_etth1
from forecasting.models import ModelConfig
from forecasting.training import fit_model
from forecasting.windows import audit_data
from run_smoke import select_device


ROOT = Path(__file__).resolve().parent
CHECKPOINT_METRIC = "validation_mean_interval_score_all_96_horizons_original_units"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_config(config):
    model = ModelConfig(**config["model"])
    settings = config["training"]
    if (model.input_length, model.n_features, model.horizon) != (96, 7, 96):
        raise ValueError("The proposal experiment fixes input [96,7] and horizon 96")
    if config["data"]["stride"] != 1 or not config["data"]["require_pinned_sha256"]:
        raise ValueError("This protocol requires hourly stride=1 and the pinned ETTh1 hash")
    if settings["checkpoint_metric"] != CHECKPOINT_METRIC:
        raise ValueError("Checkpoint selection must use the predeclared validation interval score")
    for name in ("batch_size", "max_epochs", "patience"):
        if settings[name] < 1:
            raise ValueError(f"Invalid {name}")
    for name in ("learning_rate", "max_grad_norm"):
        if settings[name] <= 0:
            raise ValueError(f"Invalid {name}")
    if settings["weight_decay"] < 0 or settings["min_improvement"] < 0:
        raise ValueError("Invalid weight decay or improvement tolerance")
    repetitions = config["repetitions"]
    if len(repetitions) < 2:
        raise ValueError("Multiple independent repetitions are required")
    seeds, repeats, quantile_seeds = [], [], []
    for record in repetitions:
        members = record["gaussian_member_seeds"]
        if len(members) != 3 or record["quantile_seed"] != members[0]:
            raise ValueError("Use three members and the predeclared first seed for paired single/quantile runs")
        seeds.extend(members)
        repeats.append(record["repeat"])
        quantile_seeds.append(record["quantile_seed"])
    if len(seeds) != len(set(seeds)) or len(repeats) != len(set(repeats)):
        raise ValueError("Ensemble repetitions must have disjoint members and distinct repeat IDs")
    if any(not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be nonnegative integers")
    evaluation = config["evaluation"]
    if evaluation["report_horizons"] != [1, 24, 96] or evaluation["ensemble_sizes"] != [2, 3]:
        raise ValueError("Report h=1/24/96 and the predeclared M=1/2/3 ablation")
    if evaluation["bootstrap_repeats"] < 2 or evaluation["random_retention_repeats"] < 1:
        raise ValueError("Invalid evaluation repetition counts")


def planned_runs(config):
    runs = []
    for repetition in config["repetitions"]:
        q_seed = repetition["quantile_seed"]
        runs.append({"run_id": f"Q_s{q_seed}", "kind": "quantile", "seed": q_seed,
                     "repeat": repetition["repeat"]})
        for seed in repetition["gaussian_member_seeds"]:
            runs.append({"run_id": f"G_s{seed}", "kind": "gaussian", "seed": seed,
                         "repeat": repetition["repeat"]})
    return runs


def initialize_experiment(output, config, data, device, resume):
    audit = audit_data(data, config["model"]["input_length"], config["model"]["horizon"],
                       config["data"]["stride"], config["data"]["require_pinned_sha256"],
                       config["data"]["volatility_history_hours"],
                       config["data"]["volatility_training_quantile"])
    hashes = training_source_hashes(ROOT)
    hashes["run_experiment.py"] = hashlib.sha256((ROOT/"run_experiment.py").read_bytes()).hexdigest()
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(f"Experiment already exists: {output}. Use --resume to continue it.")
        frozen = json.loads((output/"protocol.json").read_text())
        if frozen["config"] != config or frozen["data_sha256"] != audit["sha256"]:
            raise ValueError("Frozen configuration or data changed; use a new experiment directory")
        if (frozen["training_source_hashes"] != hashes or frozen["device"] != str(device)
                or frozen["cpu_threads"] != torch.get_num_threads()):
            raise ValueError("Training source/device changed; do not mix runs from different protocols")
    else:
        if resume:
            raise FileNotFoundError("No existing experiment to resume")
        output.mkdir(parents=True, exist_ok=True)
        source_documents = {}
        for name in ("ENM5310_Forecast_Uncertainty_Proposal.pdf", "project要求.md"):
            path = ROOT/name
            if path.exists():
                source_documents[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(output/"protocol.json", {
            "created_utc": utc_now(), "config": config, "data_sha256": audit["sha256"],
            "training_source_hashes": hashes, "source_documents_sha256": source_documents,
            "device": str(device), "cpu_threads": torch.get_num_threads(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__), "platform": platform.platform(),
            "planned_runs": planned_runs(config),
            "primary_question": "At fixed h=1/24/96, do wider intervals identify larger absolute errors?",
            "baseline": "24-hour seasonal naive point forecast; persistence is an additional point baseline",
            "ablation": "Gaussian mixture size M=1/2/3; each repetition uses its first M members",
            "test_policy": "No test inference until every planned fit completes; no test-based selection",
        })
    write_json(output/"data_audit.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"config_experiment.json")
    parser.add_argument("--csv", type=Path, default=ROOT/"data/ETTh1.csv")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"runs/project_v1")
    parser.add_argument("--stage", choices=("validate", "train", "evaluate", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    config = json.loads(args.config.read_text())
    validate_config(config)
    device = select_device(args.device)
    if args.download:
        download_etth1(args.csv)
    data = ETTh1Data(args.csv)
    output = args.output_dir.resolve()
    audit = initialize_experiment(output, config, data, device, args.resume)
    print(f"Data audit passed: {audit['rows']} rows; "
          f"windows={ {k:v['count'] for k,v in audit['window_audits'].items()} }", flush=True)
    if args.stage == "validate":
        print(f"Frozen protocol and audit: {output}")
        return
    if args.stage in ("train", "all"):
        for run in planned_runs(config):
            run_dir = output/"fits"/run["run_id"]
            status_path = run_dir/"status.json"
            if status_path.exists() and json.loads(status_path.read_text())["status"] == "complete":
                if not (run_dir/"best.pt").exists() or not (run_dir/"validation_predictions.npz").exists():
                    raise FileNotFoundError(f"Completed run lacks artifacts: {run_dir}")
                print(f"Keeping completed {run['run_id']}", flush=True)
                continue
            if run_dir.exists():
                # Preserve interrupted/failed attempts rather than silently discarding them.
                archive = output/"interrupted_attempts"/(run["run_id"]+"_"+
                          datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
                archive.parent.mkdir(exist_ok=True)
                shutil.move(str(run_dir), str(archive))
            fit_model(run["kind"], run["seed"], data, config, run_dir, device)
        summaries = [{"run_id": run["run_id"], "repeat": run["repeat"],
                      **json.loads((output/"fits"/run["run_id"]/"status.json").read_text())}
                     for run in planned_runs(config)]
        write_csv(output/"training_summary.csv", summaries)
        write_json(output/"training_complete.json", {"completed_utc": utc_now(),
                                                     "completed_fits": len(summaries)})
    if args.stage in ("evaluate", "all"):
        for run in planned_runs(config):
            status = output/"fits"/run["run_id"]/"status.json"
            if not status.exists() or json.loads(status.read_text())["status"] != "complete":
                raise RuntimeError("Test evaluation blocked: not all predeclared fits are complete")
        from forecasting.evaluation import evaluate_experiment
        evaluate_experiment(output, data, config, device)
    print(f"Finished stage={args.stage}: {output}", flush=True)


if __name__ == "__main__":
    main()
