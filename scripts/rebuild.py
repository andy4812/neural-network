"""Replay the three frozen evaluations in temporary storage, then build the exhibits."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from forecasting.anchor_analysis import analyze_anchor_experiment
from forecasting.data import ETTh1Data
from forecasting.etth2_analysis import evaluate_etth2
from forecasting.etth2_data import ETTh2Data
from forecasting.evaluation import evaluate_experiment
from forecasting.windows import audit_data
from scripts.publication import publish

RUNS = ROOT / "runs"
TABLES = {
    "project_v1": ("main_results.csv", "metrics_by_run.csv", "risk_retention.csv",
                   "paired_block_bootstrap.csv", "etth1_interval_miss_summary.json",
                   "etth1_interval_miss_forecasts.csv", "predictions_test_h1_h24_h96.csv.gz"),
    "anchor_v1": ("comparison_h1_h24_h96.csv", "paired_block_bootstrap.csv",
                  "metrics_by_run.csv", "metrics_summary.csv", "translation_stress.csv"),
    "etth2_v1": ("cross_dataset_comparison.csv", "paired_seed_results.csv",
                 "paired_block_bootstrap.csv", "stability_by_dataset.csv"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(source, target, data):
    """Use read-only inputs from the completed runs. Never reset completion flags."""
    protocol = read_json(source / "protocol.json")
    marker = "evaluation_complete.json" if source.name == "project_v1" else "complete.json"
    if read_json(source / marker)["status"] != "complete":
        raise ValueError(f"Incomplete experiment in {source}")
    if data.manifest()["sha256"] != protocol["data_sha256"]:
        raise ValueError(f"Dataset changed for {source.name}")
    locked = read_json(source / "test_checkpoint_lock.json")["checkpoint_sha256"]
    locked = {k.replace(chr(92), "/"): v for k, v in locked.items()}
    found = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (source / "fits").glob("*/best.pt")}
    if not found or found != locked:
        raise ValueError(f"Selected checkpoints changed in {source.name}")
    for key in found:
        folder = Path(key).parent
        (target / folder).mkdir(parents=True)
        for name in ("best.pt", "status.json", "history.csv", "validation_predictions.npz"):
            original, temp = source / folder / name, target / folder / name
            try:
                os.link(original, temp)
            except OSError:
                shutil.copyfile(original, temp)
    return protocol


def replay(work):
    torch.set_num_threads(2)
    data1 = ETTh1Data(ROOT / "data/ETTh1.csv")
    data2 = ETTh2Data(ROOT / "data/ETTh2.csv")
    audit_data(data1)
    project, anchor, second = [work / stage for stage in TABLES]
    primary = prepare(RUNS / project.name, project, data1)
    diagnostic = prepare(RUNS / anchor.name, anchor, data1)
    replication = prepare(RUNS / second.name, second, data2)
    config = primary["config"]
    if diagnostic["base_config"] != config or replication["base_config"] != config:
        raise ValueError("The three training protocols differ")
    evaluate_experiment(project, data1, config, torch.device("cpu"))
    analyze_anchor_experiment(anchor, project, data1, diagnostic["experiment"], config)
    settings = dict(replication["experiment"], etth1_results=anchor.name)
    evaluate_etth2(second, data2, settings, config, work)

    print(f"Replayed {sum(len(list((work / stage / 'fits').iterdir())) for stage in TABLES)} checkpoints.")


def matches_saved(source, saved):
    if saved.suffix == ".gz":
        # gzip adds a creation timestamp. Compare every byte of the uncompressed CSV.
        with gzip.open(source, "rb") as left, gzip.open(saved, "rb") as right:
            return hashlib.file_digest(left, "sha256").digest() == hashlib.file_digest(right, "sha256").digest()
    if saved.suffix == ".json":
        return source.read_text(encoding="utf-8") == saved.read_text(encoding="utf-8")
    return source.read_bytes() == saved.read_bytes()


def build_and_publish(work):
    from scripts import evaluate_etth1, make_figures

    # Keep matching originals, including the gzip header, and restore missing exports.
    # Wall-clock timings belong to the training run and are never overwritten here.
    pending = []
    for stage, files in TABLES.items():
        for name in files:
            source, saved = work/stage/name, RUNS/stage/name
            if not source.is_file():
                raise FileNotFoundError(source)
            if not saved.exists():
                pending.append((source, saved))
            elif not matches_saved(source, saved):
                raise ValueError(f"Replayed values differ from {saved}. Original kept.")

    evaluate_etth1.build(work/"project_v1", work/"results")
    make_figures.build(work, work/"figures")
    for folder in ("results", "figures"):
        pending.extend((path, ROOT/folder/path.name) for path in (work/folder).iterdir())
    publish(pending)
    print(f"Verified {sum(map(len, TABLES.values()))} exports and rebuilt the comparison tables and figures.")


def main():
    with TemporaryDirectory(dir=ROOT, prefix=".eval-") as temp:
        work = Path(temp)
        replay(work)
        build_and_publish(work)


if __name__ == "__main__":
    main()
