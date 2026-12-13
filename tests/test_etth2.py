import csv
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from forecasting.anchor import build_anchor_model, load_anchor_checkpoint, state_hash
from forecasting.artifacts import write_json
from forecasting.data import FEATURES
from forecasting.etth2_analysis import seed_stability
from forecasting.etth2_data import ETTH2_SHA256, ETTH2_URL, ETTh2Data, audit_etth2, download_etth2
from forecasting.models import ModelConfig
from run_etth2_experiment import tag_etth2_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def make_fixture(path):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", *FEATURES])
        writer.writeheader()
        for t in range(600):
            row = {f: t+i+(1000 if t >= 360 else 0) for i, f in enumerate(FEATURES)}
            writer.writerow({"date": (datetime(2020, 1, 1)+timedelta(hours=t)).isoformat(), **row})


class ETTh2Tests(unittest.TestCase):
    def test_wrong_dataset_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"wrong.csv"
            make_fixture(path)
            with self.assertRaises(ValueError):
                ETTh2Data(path)

    def test_existing_invalid_download_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"wrong.csv"
            path.write_text("wrong data")
            with self.assertRaises(ValueError):
                download_etth2(path)
            self.assertEqual(path.read_text(), "wrong data")

    def test_shared_scaler_rule_is_training_only_and_manifest_is_etth2(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fixture.csv"
            make_fixture(path)
            data = ETTh2Data(path, verify_snapshot=False)
            self.assertEqual(data.target_scaler.mean, 185.5)
            self.assertEqual(data.manifest()["source_url"], ETTH2_URL)
            self.assertEqual(data.manifest()["dataset"], "ETTh2")
            self.assertFalse(audit_etth2(data, require_pinned_hash=False)["dataset_identity_verified"])
            with self.assertRaises(ValueError):
                audit_etth2(data)

    @unittest.skipUnless((ROOT/"data/ETTh2.csv").exists(), "Download ETTh2 for real-snapshot validation")
    def test_real_snapshot_has_correct_identity_and_window_counts(self):
        path = ROOT/"data/ETTh2.csv"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), ETTH2_SHA256)
        data = ETTh2Data(path)
        audit = audit_etth2(data)
        self.assertTrue(audit["pinned_sha256_match"])
        self.assertEqual(audit["dataset"], "ETTh2")
        self.assertEqual(audit["rows"], 17420)
        self.assertEqual([v["count"] for v in audit["window_audits"].values()], [10261, 3389, 3389])
        with patch("forecasting.etth2_data.subprocess.run", side_effect=AssertionError("No network expected")):
            download_etth2(path)

    def test_metadata_tagging_does_not_change_weights(self):
        config = ModelConfig(input_length=8, n_features=7, horizon=3, patch_length=2,
                             d_model=8, n_heads=2, n_layers=1, dim_feedforward=16)
        model = build_anchor_model("relative_anchor", config)
        expected = state_hash(model)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            torch.save({"variant": "relative_anchor", "model_config": asdict(config),
                        "state_dict": model.state_dict()}, directory/"best.pt")
            write_json(directory/"status.json", {"status": "complete"})
            tag_etth2_checkpoint(directory)
            restored, metadata = load_anchor_checkpoint(directory/"best.pt")
            self.assertEqual(state_hash(restored), expected)
            self.assertEqual(metadata["dataset"], "ETTh2")
            self.assertFalse(metadata["ETTh2_test_used_for_selection"])

    def test_mean_improvement_is_not_stable_when_one_seed_fails(self):
        rows = []
        for h in (24, 96):
            for seed in (0, 3, 6):
                for method, mae, bias in (("absolute", 3., 2.),
                                          ("relative_anchor", 1. if seed != 6 else 3.1, .5)):
                    rows.append({"method": method, "seed": seed, "split": "test", "horizon": h,
                                 "mae": mae, "signed_bias": bias, "absolute_signed_bias": abs(bias)})
            rows.append({"method": "persistence", "seed": "deterministic", "split": "test",
                         "horizon": h, "mae": 2.5, "signed_bias": 0., "absolute_signed_bias": 0.})
        pairs, summary = seed_stability(rows, "ETTh2", "test")
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(r["mae_improved_seeds"] == 2 for r in summary))
        self.assertTrue(all(r["absolute_bias_improved_seeds"] == 3 for r in summary))
        self.assertFalse(any(r["strict_stability_at_horizon"] for r in summary))

    def test_stability_requires_both_bias_and_mae_to_improve(self):
        rows = []
        for h in (24, 96):
            for seed in (0, 3, 6):
                for method, mae, bias in (("absolute", 3., 2.), ("relative_anchor", 2., 2.1)):
                    rows.append({"method": method, "seed": seed, "split": "test", "horizon": h,
                                 "mae": mae, "signed_bias": bias, "absolute_signed_bias": bias})
            rows.append({"method": "persistence", "seed": "deterministic", "split": "test",
                         "horizon": h, "mae": 2.5, "signed_bias": 0., "absolute_signed_bias": 0.})
        _, summary = seed_stability(rows, "ETTh2", "test")
        self.assertFalse(any(r["strict_stability_at_horizon"] for r in summary))


if __name__ == "__main__":
    unittest.main()
