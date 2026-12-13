"""Complete forecast windows and data audit, independent of model training."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import DATA_SHA256, ETTh1Data, FEATURES


class WindowDataset(Dataset):
    def __init__(self, data: ETTh1Data, split: str, input_length: int = 96,
                 horizon: int = 96, stride: int = 1):
        if min(input_length, horizon, stride) <= 0:
            raise ValueError("Window lengths and stride must be positive")
        self.data, self.split = data, split
        self.input_length, self.horizon = input_length, horizon
        start, end = data.bounds(split)
        self.origins = np.arange(max(input_length - 1, start - 1), end - horizon,
                                 stride, dtype=np.int64)
        if not len(self.origins):
            raise ValueError(f"No complete forecast windows for {split}")
        if self.origins[0] + 1 < start or self.origins[-1] + horizon >= end:
            raise AssertionError("Target window leaks across its assigned split")

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        t = int(self.origins[index])
        return {
            "x": self.data.normalized[t-self.input_length+1:t+1],
            "y": self.data.normalized[t+1:t+1+self.horizon, -1],
            "origin_id": t,
        }

    def raw_targets(self) -> np.ndarray:
        target = self.data.raw[:, -1].numpy()
        return target[self.origins[:, None] + np.arange(1, self.horizon + 1)]

    def seasonal_naive(self, period: int = 24) -> np.ndarray:
        if period <= 0 or period > self.input_length:
            raise ValueError("Seasonal period must fit inside the observed history")
        h = np.arange(1, self.horizon + 1)
        offsets = h - ((h + period - 1) // period) * period
        indices = self.origins[:, None] + offsets
        if indices.min() < 0 or not np.all(indices <= self.origins[:, None]):
            raise AssertionError("Seasonal baseline accessed a future observation")
        return self.data.raw[:, -1].numpy()[indices]


@dataclass
class VolatilityGroups:
    values: np.ndarray
    threshold: float
    history_hours: int
    training_quantile: float

    def labels(self, origins: np.ndarray) -> np.ndarray:
        values = self.values[origins]
        if not np.isfinite(values).all():
            raise ValueError("Volatility requires enough observed history")
        return np.where(values > self.threshold, "high", "ordinary")


def volatility_groups(data: ETTh1Data, training_origins: np.ndarray,
                      history_hours: int = 24, training_quantile: float = .8) -> VolatilityGroups:
    if history_hours < 2 or not 0 < training_quantile < 1:
        raise ValueError("Invalid historical volatility definition")
    target = data.raw[:, -1].double().numpy()
    past = np.lib.stride_tricks.sliding_window_view(target, history_hours)
    values = np.full(len(target), np.nan)
    # For origin t: 24 observed values [t-23,t], hence 23 differences. ddof=0.
    values[history_hours-1:] = np.diff(past, axis=-1).std(axis=-1, ddof=0)
    if not np.isfinite(values[training_origins]).all():
        raise ValueError("Training origins contain insufficient volatility history")
    threshold = float(np.quantile(values[training_origins], training_quantile))
    return VolatilityGroups(values, threshold, history_hours, training_quantile)


def audit_data(data: ETTh1Data, input_length: int = 96, horizon: int = 96,
               stride: int = 1, require_pinned_hash: bool = True,
               volatility_history: int = 24, volatility_quantile: float = .8) -> dict:
    manifest = data.manifest()
    actual_hash = hashlib.sha256(data.path.read_bytes()).hexdigest()
    if require_pinned_hash and actual_hash != DATA_SHA256:
        raise ValueError("ETTh1 file hash differs from the pinned official snapshot")
    datasets = {s: WindowDataset(data, s, input_length, horizon, stride)
                for s in ("train", "validation", "test")}
    groups = volatility_groups(data, datasets["train"].origins,
                               volatility_history, volatility_quantile)
    raw = data.raw.double().numpy()
    manifest.update({
        "status": "passed",
        "pinned_sha256_match": actual_hash == DATA_SHA256,
        "schema": ["date", *FEATURES], "missing_cells": 0,
        "nonfinite_values": 0, "duplicate_timestamps": 0,
        "nonhourly_intervals": 0,
        "cleaning": "none; no interpolation, sorting, clipping or row removal",
        "feature_summary": {f: {
            "min": float(raw[:, i].min()), "max": float(raw[:, i].max()),
            "zero_count": int((raw[:, i] == 0).sum()),
            "negative_count": int((raw[:, i] < 0).sum()),
        } for i, f in enumerate(FEATURES)},
        "window_spec": {"input_length": input_length, "horizon": horizon, "stride": stride},
        "volatility": {"history_hours": volatility_history,
                       "differences_per_origin": volatility_history - 1, "ddof": 0,
                       "training_quantile": volatility_quantile, "threshold": groups.threshold,
                       "fit_origins": "training_forecast_origins_only",
                       "high_rule": "historical_volatility > threshold"},
        "window_audits": {},
    })
    for split, dataset in datasets.items():
        start, end = data.bounds(split)
        origins = dataset.origins
        # Vectorized checks cover EVERY origin, including the final valid target window.
        checks = {
            "all_histories_nonnegative": bool(np.all(origins - input_length + 1 >= 0)),
            "all_target_starts_in_split": bool(np.all(origins + 1 >= start)),
            "all_target_ends_in_split": bool(np.all(origins + horizon < end)),
            "unique_sorted_origins": bool(np.all(np.diff(origins) > 0)),
        }
        if not all(checks.values()):
            raise AssertionError(f"Window audit failed for {split}: {checks}")
        labels = groups.labels(origins)
        manifest["window_audits"][split] = {
            "count": len(dataset), "first_origin_row": int(origins[0]),
            "last_origin_row": int(origins[-1]),
            "first_input_start": data.times[origins[0]-input_length+1].isoformat(sep=" "),
            "first_origin": data.times[origins[0]].isoformat(sep=" "),
            "first_target": data.times[origins[0]+1].isoformat(sep=" "),
            "last_target": data.times[origins[-1]+horizon].isoformat(sep=" "),
            "regime_counts": {r: int((labels == r).sum()) for r in ("ordinary", "high")},
            "checks": checks,
        }
    # Distinct chronological splits have disjoint label timestamps, even though past
    # contexts and targets WITHIN one split can overlap across forecast origins.
    manifest["target_split_overlap"] = False
    manifest["within_split_windows_overlap"] = stride < horizon
    manifest["test_used_for_model_selection"] = False
    return manifest
