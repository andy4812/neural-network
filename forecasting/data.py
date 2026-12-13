"""ETTh1 data contract with chronological splits and training-only scaling."""

import csv
import hashlib
import math
import shutil
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import torch
from torch import Tensor


FEATURES = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
DATA_COMMIT = "11ab373cf9c9f5be7698e219a5a170e1b1c8a930"
DATA_URL = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{DATA_COMMIT}/ETT-small/ETTh1.csv"
DATA_SHA256 = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"


@dataclass(frozen=True)
class TargetScaler:
    mean: float
    std: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.mean) or not math.isfinite(self.std) or self.std <= 0:
            raise ValueError("Target mean/std must be finite, with std > 0")

    def inverse(self, value: Tensor) -> Tensor:
        return value * self.std + self.mean

    def inverse_variance(self, variance: Tensor) -> Tensor:
        return variance * self.std ** 2


@dataclass
class ForecastBatch:
    x: Tensor               # Standardized [B, L, C].
    y: Tensor               # Standardized [B, H].
    y_raw: Tensor           # Original OT scale [B, H].
    origin_ids: list[int]   # Row index of the LAST observed hour.
    origin_times: list[datetime]
    target_times: list[list[datetime]]
    target_scaler: TargetScaler

    def validate(self) -> None:
        if self.x.ndim != 3 or self.y.ndim != 2 or self.y_raw.shape != self.y.shape:
            raise ValueError("Expected x [B,L,C] and y/y_raw [B,H]")
        batch_size, horizon = self.y.shape
        if self.x.shape[0] != batch_size or batch_size == 0 or horizon == 0:
            raise ValueError("Batch dimensions do not match or batch is empty")
        if any(not torch.isfinite(t).all() for t in (self.x, self.y, self.y_raw)):
            raise ValueError("Batch contains NaN or infinity")
        if not torch.allclose(self.target_scaler.inverse(self.y), self.y_raw,
                              atol=1e-4, rtol=1e-5):
            raise ValueError("y, y_raw and target scaler disagree")
        if any(len(v) != batch_size for v in
               (self.origin_ids, self.origin_times, self.target_times)):
            raise ValueError("Metadata batch size does not match tensors")
        if len(set(self.origin_ids)) != batch_size:
            raise ValueError("Duplicate origin_id in this batch")
        for origin, targets in zip(self.origin_times, self.target_times):
            if len(targets) != horizon or any(
                stamp != origin + timedelta(hours=h)
                for h, stamp in enumerate(targets, start=1)
            ):
                raise ValueError("Expected target_time = origin_time + horizon hours")

    def to(self, device: str | torch.device) -> "ForecastBatch":
        return replace(self, x=self.x.to(device), y=self.y.to(device),
                       y_raw=self.y_raw.to(device))


def download_etth1(path: Path) -> None:
    """Use curl's normal certificate verification; never replace an existing CSV."""
    if path.exists():
        return
    if shutil.which("curl") is None:
        raise RuntimeError(f"curl is unavailable. Download {DATA_URL} to {path} manually.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    try:
        subprocess.run([
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--max-time", "60", "--output", str(temporary), DATA_URL,
        ], check=True)
        # A failed/empty transfer must never become the dataset file.
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != DATA_SHA256:
            raise ValueError("Downloaded dataset does not match the pinned ETTh1 SHA256")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ETTh1Data:
    def __init__(self, path: Path):
        self.path = Path(path)
        with self.path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["date", *FEATURES]:
                raise ValueError("CSV must have exactly date and the seven ordered ETTh1 columns")
            rows = list(reader)
        if any(None in row or any(value is None or not value.strip() for value in row.values())
               for row in rows):
            raise ValueError("Dataset contains missing cells or inconsistent row lengths")
        self.times = [datetime.fromisoformat(row["date"]) for row in rows]
        if len(self.times) < 500 or any(
            b - a != timedelta(hours=1) for a, b in zip(self.times, self.times[1:])
        ):
            raise ValueError("Expected at least 500 strictly consecutive hourly observations")
        self.raw = torch.tensor([[float(row[f]) for f in FEATURES] for row in rows],
                                dtype=torch.float32)
        if not torch.isfinite(self.raw).all():
            raise ValueError("Dataset contains missing or nonfinite numerical values")
        self.train_end = int(len(rows) * 0.6)
        self.val_end = int(len(rows) * 0.8)
        training = self.raw[:self.train_end].double()
        # Population std, fitted once to TRAIN timestamps only; no validation leakage.
        self.mean = training.mean(dim=0).float()
        self.std = training.std(dim=0, correction=0).float().clamp_min(1e-6)
        self.normalized = (self.raw - self.mean) / self.std
        self.target_scaler = TargetScaler(self.mean[-1].item(), self.std[-1].item())

    def bounds(self, split: str) -> tuple[int, int]:
        partitions = {"train": (0, self.train_end),
                      "validation": (self.train_end, self.val_end),
                      "test": (self.val_end, len(self.times))}
        if split not in partitions:
            raise ValueError(f"Unknown split: {split}")
        return partitions[split]

    def make_batch(self, split: str, batch_size: int, input_length: int = 96,
                   horizon: int = 96) -> ForecastBatch:
        if min(batch_size, input_length, horizon) <= 0:
            raise ValueError("Batch size and window lengths must be positive")
        start, end = self.bounds(split)
        # All labels [t+1,t+H] stay in this split. Past context may cross its left edge.
        first_origin = max(input_length - 1, start - 1)
        origins = list(range(first_origin, min(first_origin + batch_size, end - horizon)))
        if len(origins) != batch_size:
            raise ValueError(f"Not enough full windows in {split} for this batch")
        batch = ForecastBatch(
            x=torch.stack([self.normalized[t-input_length+1:t+1] for t in origins]),
            y=torch.stack([self.normalized[t+1:t+1+horizon, -1] for t in origins]),
            y_raw=torch.stack([self.raw[t+1:t+1+horizon, -1] for t in origins]),
            origin_ids=origins,
            origin_times=[self.times[t] for t in origins],
            target_times=[self.times[t+1:t+1+horizon] for t in origins],
            target_scaler=self.target_scaler,
        )
        batch.validate()
        return batch

    def manifest(self) -> dict:
        return {
            "source_url": DATA_URL,
            "source_commit": DATA_COMMIT,
            "csv_path": str(self.path.resolve()),
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "rows": len(self.times), "feature_order": list(FEATURES), "target": "OT",
            "feature_mean": self.mean.tolist(), "feature_std": self.std.tolist(),
            "scaler_fit": "training_timestamps_only", "std_correction": 0,
            "splits": {name: {
                "start_row_inclusive": self.bounds(name)[0],
                "end_row_exclusive": self.bounds(name)[1],
                "first_timestamp": self.times[self.bounds(name)[0]].isoformat(sep=" "),
                "last_timestamp": self.times[self.bounds(name)[1]-1].isoformat(sep=" "),
            } for name in ("train", "validation", "test")},
        }
