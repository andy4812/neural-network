"""Compare the three completed runs with the recorded tables, read-only historical comparison."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
ARCHIVE = ROOT / "archive/results/teammate"
STAGES = ("project_v1", "anchor_v1", "etth2_v1")
KEYS = ("dataset", "split", "method", "regime", "horizon", "seed", "repeat",
        "comparison", "metric", "block_hours", "block_length_origins",
        "uncertainty_score", "retained_fraction_requested")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    indexed = {tuple(row.get(k) for k in KEYS): row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f"Empty or duplicate row keys in {path}")
    return indexed


def compare_tables(reference, local):
    """Match by experiment identifiers so row order cannot change the result."""
    old, new = read_table(reference), read_table(local)
    if old.keys() != new.keys():
        raise ValueError(f"Different experiment rows in {local}")
    changes = {}
    for key, row in old.items():
        other = new[key]
        if row.keys() != other.keys():
            raise ValueError(f"Different columns in {local}")
        for field, value in row.items():
            if value == other[field]:
                continue
            try:
                delta = abs(float(value) - float(other[field]))
            except ValueError:
                raise ValueError(f"Changed field {field} at {key} in {local}") from None
            if not math.isfinite(delta):
                raise ValueError(f"Nonfinite difference in {local}")
            changes[field] = max(changes.get(field, 0), delta)
    print(f"{reference.parent.name}/{reference.name} ({len(old)} rows)  max absolute changes",
          " ".join(f"{k}={v:.6g}" for k, v in changes.items()) or "none")
    return old, new


def share_prediction(original, replay):
    """Both names are required for frozen replay. Only share identical, completed files."""
    if original.is_symlink() or replay.is_symlink() or replay.samefile(original):
        return 0
    if digest(original) != digest(replay):
        return 0
    temp = replay.with_name(f".{uuid4().hex}.link")
    temp.hardlink_to(original)
    try:
        temp.replace(replay)
    finally:
        temp.unlink(missing_ok=True)
    return 1


def shared_tables():
    return {
        RUNS / "etth2_v1/stability_by_dataset.csv": ARCHIVE / "etth2_v1/stability_by_dataset.csv",
        RUNS / "project_v1/data_audit.json": ROOT / "data/data_audit.json",
        RUNS / "anchor_v1/data_audit.json": ROOT / "data/data_audit.json",
    }


def resolve_table(local, index):
    """Only accept a missing local copy with a previously verified content match."""
    if local.is_file():
        return local
    target = shared_tables().get(local)
    key = local.relative_to(RUNS).as_posix()
    if target and key in index and digest(target) == index[key]["sha256"]:
        return target
    raise FileNotFoundError(f"Missing local output or changed shared file: {local}")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    provenance = json.loads((ARCHIVE / "PROVENANCE.json").read_text(encoding="utf-8"))
    hashes = {f["path"]: f["sha256"] for f in provenance["copied_files"]}
    index_path = ROOT / "archive/results/shared_outputs.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for stage in STAGES:
        folder = RUNS / stage
        marker = "evaluation_complete.json" if stage == "project_v1" else "complete.json"
        if json.loads((folder / marker).read_text())["status"] != "complete":
            raise ValueError(f"Incomplete run in {folder}")
        prior = provenance["portable_protocol_snapshots"][stage]
        current = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        for key in ("config", "base_config", "experiment", "planned_runs", "data_sha256", "device", "cpu_threads"):
            if current.get(key) != prior.get(key):
                raise ValueError(f"{stage} differs on {key}")
        for name, checksum in hashes.items():
            if not name.startswith(f"results/{stage}/") or not name.endswith(".csv"):
                continue
            ref = ARCHIVE / Path(name).relative_to("results")
            # The shared stability table was identical. Verify it against the original
            # digest instead of keeping or assuming a second copy.
            if name == "results/etth2_v1/stability_by_dataset.csv" and not ref.exists():
                if digest(folder / ref.name) != checksum:
                    raise ValueError("Local stability table differs from the archived checksum")
                print("ETTh2 stability counts match the archived checksum.")
                continue
            if digest(ref) != checksum:
                raise ValueError(f"Recorded table differs from its provenance: {ref}")
            old, new = compare_tables(ref, resolve_table(folder / ref.name, index))
            if ref.name == "main_results.csv":
                print("Model, horizon, recorded MAE, local MAE, recorded coverage, local coverage")
                for key, row in old.items():
                    print(row["method"], row["horizon"], row["mae_mean"], new[key]["mae_mean"],
                          row["coverage90_mean"], new[key]["coverage90_mean"])




if __name__ == "__main__":
    main()
