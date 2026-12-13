"""Second-dataset replication: fixed Gaussian/relative-anchor methods and seeds."""

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

from forecasting.anchor import load_anchor_checkpoint, state_hash
from forecasting.anchor_training import fit_anchor
from forecasting.artifacts import write_csv, write_json
from forecasting.etth2_data import ETTh2Data, audit_etth2, download_etth2
from run_anchor_experiment import frozen_hashes


ROOT = Path(__file__).resolve().parent


def source_hashes():
    result = frozen_hashes()
    for name in ("forecasting/etth2_data.py", "run_etth2_experiment.py"):
        result[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return result


def tag_etth2_checkpoint(directory):
    path = directory/"best.pt"
    model, checkpoint = load_anchor_checkpoint(path)
    before = state_hash(model)
    checkpoint.update(dataset="ETTh2", status="ETTh2_validation_selected_fixed_ETTh1_design",
                      ETTh2_test_used_for_selection=False, initialized_from="seed_not_ETTh1_weights")
    temporary = directory/"best.pt.part"
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    restored, _ = load_anchor_checkpoint(path)
    assert state_hash(restored) == before, "Dataset metadata tagging changed model weights"
    status_path = directory/"status.json"
    status = json.loads(status_path.read_text())
    status.update(dataset="ETTh2", ETTh2_test_used_for_selection=False)
    write_json(status_path, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"config_etth2.json")
    parser.add_argument("--csv", type=Path, default=ROOT/"data/ETTh2.csv")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"runs/etth2_v1")
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    experiment = json.loads(args.config.read_text())
    if (experiment["dataset"] != "ETTh2" or experiment["variants"] != ["absolute", "relative_anchor"]
            or experiment["seeds"] != [0, 3, 6]):
        raise ValueError("This replication fixes ETTh2, two methods, and seeds 0/3/6")
    reference_path = ROOT/experiment["reference_protocol"]
    reference = json.loads(reference_path.read_text())
    if reference["source_hashes"] != frozen_hashes():
        raise ValueError("ETTh1 method/training code changed")
    if reference["torch_version"] != str(torch.__version__) or reference["python_version"] != platform.python_version():
        raise ValueError("Use the same Python/PyTorch environment as the ETTh1 comparison")
    base = reference["base_config"]
    if args.download:
        download_etth2(args.csv)
    data = ETTh2Data(args.csv)
    audit = audit_etth2(data)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError("Use a new directory or --resume; existing results were kept")
        frozen = json.loads((output/"protocol.json").read_text())
        if (frozen["experiment"] != experiment or frozen["base_config"] != base
                or frozen["source_hashes"] != source_hashes() or frozen["data_sha256"] != audit["sha256"]):
            raise ValueError("Frozen ETTh2 protocol/source/data changed")
    else:
        if args.resume:
            raise FileNotFoundError("No ETTh2 experiment to resume")
        output.mkdir(parents=True)
        write_json(output/"protocol.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "dataset": "ETTh2",
            "experiment": experiment, "base_config": base, "source_hashes": source_hashes(),
            "data_sha256": audit["sha256"], "reference_protocol": str(reference_path.resolve()),
            "reference_protocol_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "model_training_settings_unchanged": True,
            "ETTh1_weights_transferred": False, "scaler_fit": "ETTh2_training_timestamps_only",
            "ETTh2_test_used_for_design_or_selection": False,
            "python_version": platform.python_version(), "torch_version": str(torch.__version__),
            "device": "cpu", "cpu_threads": 2,
        })
        write_json(output/"data_audit.json", audit)
    print(f"ETTh2 audit PASS: {audit['rows']} rows; "
          f"windows={ {s:v['count'] for s,v in audit['window_audits'].items()} }", flush=True)
    if args.stage in ("train", "all"):
        for variant in experiment["variants"]:
            for seed in experiment["seeds"]:
                directory = output/"fits"/f"{variant}_s{seed}"
                status = directory/"status.json"
                if status.exists() and json.loads(status.read_text())["status"] == "complete":
                    if not (directory/"best.pt").exists() or not (directory/"validation_predictions.npz").exists():
                        raise FileNotFoundError("Completed fit lacks artifacts")
                    continue
                if directory.exists():
                    archive = output/"interrupted_attempts"/(directory.name+"_"+
                              datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
                    archive.parent.mkdir(exist_ok=True)
                    shutil.move(str(directory), str(archive))
                fit_anchor(variant, seed, data, base, directory, device)
                tag_etth2_checkpoint(directory)
    paired = []
    for seed in experiment["seeds"]:
        statuses = []
        for variant in experiment["variants"]:
            directory = output/"fits"/f"{variant}_s{seed}"
            if not (directory/"status.json").exists():
                raise RuntimeError("All six fits must complete before ETTh2 test inference")
            status = json.loads((directory/"status.json").read_text())
            if status["status"] != "complete" or status.get("dataset") != "ETTh2":
                raise RuntimeError("Fit incomplete or incorrectly tagged")
            statuses.append(status)
        assert statuses[0]["initial_state_sha256"] == statuses[1]["initial_state_sha256"]
        prior = json.loads((ROOT/experiment["etth1_results"]/"fits"/f"absolute_s{seed}"/"status.json").read_text())
        assert statuses[0]["initial_state_sha256"] == prior["initial_state_sha256"]
        paired.append({"seed": seed, "identical_initial_weights_between_arms": True,
                       "same_seed_initialization_as_ETTh1": True,
                       "parameter_count": statuses[0]["parameter_count"]})
    summaries = [json.loads((output/"fits"/f"{v}_s{s}"/"status.json").read_text())
                 for v in experiment["variants"] for s in experiment["seeds"]]
    write_csv(output/"training_summary.csv", summaries)
    write_csv(output/"paired_initialization_check.csv", paired)
    if args.stage in ("evaluate", "all"):
        from forecasting.etth2_analysis import evaluate_etth2
        evaluate_etth2(output, data, experiment, base, ROOT)
    print(f"Finished: {output}", flush=True)


if __name__ == "__main__":
    main()
