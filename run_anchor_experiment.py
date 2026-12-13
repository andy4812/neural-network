"""Matched Gaussian controls for long-horizon positive bias; preserve proposal_v1."""

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from forecasting.anchor_training import fit_anchor
from forecasting.artifacts import training_source_hashes, write_csv, write_json
from forecasting.data import ETTh1Data
from forecasting.windows import audit_data


ROOT = Path(__file__).resolve().parent


def frozen_hashes():
    hashes = training_source_hashes(ROOT)
    for name in ("forecasting/anchor.py", "forecasting/anchor_training.py", "run_anchor_experiment.py"):
        hashes[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return hashes


def verify_replay(reference, output, seeds):
    records = []
    for seed in seeds:
        old_path = reference/"fits"/f"G_s{seed}"
        new_path = output/"fits"/f"absolute_s{seed}"
        old = json.loads((old_path/"status.json").read_text())
        new = json.loads((new_path/"status.json").read_text())
        with np.load(old_path/"validation_predictions.npz") as a, np.load(new_path/"validation_predictions.npz") as b:
            np.testing.assert_array_equal(a["origin_id"], b["origin_id"])
            difference = float(np.max(np.abs(a["quantiles"]-b["quantiles"])))
            np.testing.assert_allclose(a["quantiles"], b["quantiles"], atol=1e-4, rtol=1e-5)
        assert old["best_epoch"] == new["best_epoch"]
        assert old["epochs_run"] == new["epochs_run"]
        np.testing.assert_allclose(old["best_validation_interval_score"], new["best_validation_interval_score"],
                                   atol=1e-5, rtol=1e-6)
        hashes = [json.loads((output/"fits"/f"{v}_s{seed}"/"status.json").read_text())["initial_state_sha256"]
                  for v in ("absolute", "output_anchor", "relative_anchor")]
        assert len(set(hashes)) == 1, "Paired arms did not start from identical weights"
        records.append({"seed": seed, "original_best_epoch": old["best_epoch"],
                        "replay_best_epoch": new["best_epoch"], "max_validation_quantile_difference": difference,
                        "identical_initial_weights_across_variants": True})
    write_csv(output/"absolute_replay_verification.csv", records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"config_anchor.json")
    parser.add_argument("--csv", type=Path, default=ROOT/"data/ETTh1.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"runs/anchor_v1")
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")  # Match the archived experiment, not an unpaired GPU run.
    experiment = json.loads(args.config.read_text())
    if experiment["seeds"] != [0, 3, 6] or experiment["variants"] != ["absolute", "output_anchor", "relative_anchor"]:
        raise ValueError("This controlled follow-up fixes three paired seeds and three model variants")
    reference = (ROOT/experiment["reference_experiment"]).resolve()
    old_protocol = json.loads((reference/"protocol.json").read_text())
    if old_protocol["device"] != "cpu" or old_protocol["torch_version"] != str(torch.__version__):
        raise ValueError("Match the original CPU/PyTorch environment before replaying controls")
    original_hashes = training_source_hashes(ROOT)
    for name, digest in original_hashes.items():
        if digest != old_protocol["training_source_hashes"][name]:
            raise ValueError(f"Original frozen source changed: {name}")
    base_config = old_protocol["config"]
    data = ETTh1Data(args.csv)
    audit = audit_data(data)
    if audit["sha256"] != old_protocol["data_sha256"]:
        raise ValueError("Dataset changed")
    output = args.output_dir.resolve()
    reference_hashes = {str(p.relative_to(reference)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for seed in experiment["seeds"]
                        for p in (reference/"fits"/f"G_s{seed}"/"best.pt",)}
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError("Use a new output directory or --resume")
        frozen = json.loads((output/"protocol.json").read_text())
        if (frozen["experiment"] != experiment or frozen["base_config"] != base_config
                or frozen["source_hashes"] != frozen_hashes()
                or frozen["reference_checkpoint_hashes"] != reference_hashes):
            raise ValueError("Frozen follow-up protocol/source/reference changed")
    else:
        if args.resume:
            raise FileNotFoundError("No existing follow-up experiment")
        output.mkdir(parents=True)
        write_json(output/"protocol.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": experiment, "base_config": base_config, "data_sha256": audit["sha256"],
            "source_hashes": frozen_hashes(), "reference_checkpoint_hashes": reference_hashes,
            "reference_protocol_sha256": hashlib.sha256((reference/"protocol.json").read_bytes()).hexdigest(),
            "python_version": platform.python_version(), "torch_version": str(torch.__version__),
            "device": "cpu", "cpu_threads": 2,
            "design": "Paired initial weights and batch shuffles; same Gaussian NLL, architecture, budget and validation checkpoint rule",
            "exploratory_post_test": True,
            "test_policy": "All nine fits and original-control validation replay must pass before new test inference",
        })
        write_json(output/"data_audit.json", audit)
    if args.stage in ("train", "all"):
        for variant in experiment["variants"]:
            for seed in experiment["seeds"]:
                directory = output/"fits"/f"{variant}_s{seed}"
                status = directory/"status.json"
                if status.exists() and json.loads(status.read_text())["status"] == "complete":
                    if not (directory/"best.pt").exists() or not (directory/"validation_predictions.npz").exists():
                        raise FileNotFoundError(f"Incomplete artifacts: {directory}")
                    continue
                if directory.exists():
                    target = output/"interrupted_attempts"/(directory.name+"_"+
                              datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
                    target.parent.mkdir(exist_ok=True)
                    shutil.move(str(directory), str(target))
                fit_anchor(variant, seed, data, base_config, directory, device)
        summaries = [json.loads((output/"fits"/f"{variant}_s{seed}"/"status.json").read_text())
                     for variant in experiment["variants"] for seed in experiment["seeds"]]
        write_csv(output/"training_summary.csv", summaries)
    for variant in experiment["variants"]:
        for seed in experiment["seeds"]:
            status = output/"fits"/f"{variant}_s{seed}"/"status.json"
            if not status.exists() or json.loads(status.read_text())["status"] != "complete":
                raise RuntimeError("Not all paired fits complete; test inference is blocked")
    replay = verify_replay(reference, output, experiment["seeds"])
    print(f"Original-control replay passed for {len(replay)} seeds.", flush=True)
    if args.stage in ("evaluate", "all"):
        from forecasting.anchor_analysis import analyze_anchor_experiment
        analyze_anchor_experiment(output, reference, data, experiment, base_config)
    print(f"Finished: {output}", flush=True)


if __name__ == "__main__":
    main()
