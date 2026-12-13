"""Numerical contracts, leakage checks and a real optimizer/checkpoint/CSV round-trip."""

import csv
import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist

import torch
from torch.nn import functional as F

from forecasting.data import ETTh1Data, FEATURES, ForecastBatch, TargetScaler
from forecasting.engine import load_checkpoint, save_checkpoint, train_one_batch
from forecasting.export import PREDICTION_FIELDS, export_predictions, predict_original
from forecasting.losses import gaussian_nll, pinball_loss
from forecasting.models import ModelConfig, PatchTransformerBackbone, build_model


torch.set_num_threads(2)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.config = ModelConfig(input_length=8, n_features=2, horizon=3,
                                  patch_length=2, d_model=8, n_heads=2,
                                  n_layers=2, dim_feedforward=16, dropout=0)

    def batch(self):
        y = torch.tensor([[0., 1., -1.], [1., -2., 2.]])
        scaler = TargetScaler(20., 4.)
        times = [datetime(2020, 1, 1), datetime(2020, 1, 2)]
        return ForecastBatch(torch.randn(2, 8, 2), y, scaler.inverse(y), [10, 34], times,
                             [[t + timedelta(hours=h) for h in (1, 2, 3)] for t in times], scaler)

    def test_patch_time_and_channel_order(self):
        x = torch.arange(16.).reshape(1, 8, 2)
        patches = PatchTransformerBackbone(self.config).patchify(x)
        torch.testing.assert_close(patches[0, 0], torch.tensor([0., 1., 2., 3.]))
        torch.testing.assert_close(patches[0, 1], torch.tensor([4., 5., 6., 7.]))

    def test_invalid_shapes_and_configuration_are_rejected(self):
        with self.assertRaises(ValueError):
            ModelConfig(d_model=63, n_heads=4)
        with self.assertRaises(ValueError):
            PatchTransformerBackbone(self.config)(torch.zeros(2, 2, 8))

    def test_pinball_values_and_gradient_direction(self):
        q = torch.zeros(1, 1, 1, requires_grad=True)
        loss = pinball_loss(q, torch.ones(1, 1), levels=(0.9,))
        self.assertAlmostEqual(loss.item(), 0.9, places=6)
        loss.backward()
        self.assertAlmostEqual(q.grad.item(), -0.9, places=6)
        loss = pinball_loss(q.detach(), -torch.ones(1, 1), levels=(0.9,))
        self.assertAlmostEqual(loss.item(), 0.1, places=6)

    def test_gaussian_loss_matches_pytorch_and_known_value(self):
        mean = torch.tensor([[0., 2.]])
        variance = torch.tensor([[1., 0.5]])
        y = torch.tensor([[1., 3.]])
        expected = F.gaussian_nll_loss(mean, y, variance, full=False)
        torch.testing.assert_close(gaussian_nll(mean, variance, y), expected)
        self.assertAlmostEqual(gaussian_nll(torch.zeros(1, 1), torch.ones(1, 1),
                                           torch.ones(1, 1)).item(), 0.5)
        with self.assertRaises(ValueError):
            gaussian_nll(mean, -variance, y)

    def test_ordered_outputs_positive_variance_and_separate_weights(self):
        batch = self.batch()
        q_model = build_model("quantile", self.config)
        g_model = build_model("gaussian", self.config)
        q = q_model(batch.x)["quantiles"]
        v = g_model(batch.x)["variance"]
        self.assertEqual(tuple(q.shape), (2, 3, 3))
        self.assertTrue(torch.all(q[..., 0] <= q[..., 1]))
        self.assertTrue(torch.all(q[..., 1] <= q[..., 2]))
        self.assertTrue(torch.all(v > 0))
        self.assertNotEqual(q_model.backbone.position.data_ptr(), g_model.backbone.position.data_ptr())
        self.assertNotEqual(q_model.backbone.layers[0].self_attn.in_proj_weight.data_ptr(),
                            q_model.backbone.layers[1].self_attn.in_proj_weight.data_ptr())

    def test_scaling_of_mean_variance_and_gaussian_quantiles(self):
        model = build_model("gaussian", self.config)
        with torch.no_grad():
            model.head.weight.zero_()
            # Set normalized mean=0 and variance=1, independent of the encoder output.
            raw = math.log(math.expm1(1 - self.config.variance_floor))
            model.head.bias.copy_(torch.tensor([0., raw] * self.config.horizon))
        result = predict_original(model, torch.zeros(2, 8, 2), TargetScaler(20., 4.))
        torch.testing.assert_close(result["mean"], torch.full((2, 3), 20.))
        torch.testing.assert_close(result["variance"], torch.full((2, 3), 16.))
        endpoints = torch.tensor([20 + 4 * NormalDist().inv_cdf(p) for p in (.05, .5, .95)])
        torch.testing.assert_close(result["quantiles"][0, 0], endpoints)

    def test_single_update_restore_and_export_both_methods(self):
        batch = self.batch()
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("quantile", "gaussian"):
                with self.subTest(kind=kind):
                    model = build_model(kind, self.config)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                    report = train_one_batch(model, batch, optimizer, verify_update=True)
                    self.assertGreater(report["parameter_update_l2"], 0)
                    self.assertTrue(math.isfinite(report["loss"]))
                    prediction = predict_original(model, batch.x, batch.target_scaler)
                    # eval() disables dropout; repeated prediction must agree.
                    torch.testing.assert_close(predict_original(model, batch.x,
                                                               batch.target_scaler)["quantiles"],
                                               prediction["quantiles"])
                    path = Path(folder) / f"{kind}.csv"
                    count = export_predictions(path, batch, prediction, kind, "test", 5)
                    with path.open(newline="") as f:
                        reader = csv.DictReader(f)
                        self.assertEqual(reader.fieldnames, list(PREDICTION_FIELDS))
                        rows = list(reader)
                    self.assertEqual(count, 6)
                    self.assertEqual(len(rows), 6)
                    self.assertEqual(float(rows[0]["y_true"]), 20.)
                    self.assertEqual(rows[0]["horizon"], "1")
                    self.assertEqual(rows[0]["target_time"], "2020-01-01 01:00:00")
                    saved = Path(folder) / f"{kind}.pt"
                    save_checkpoint(saved, model, optimizer, 5, batch, {})
                    restored, metadata = load_checkpoint(saved)
                    self.assertEqual(metadata["completed_optimizer_steps"], 1)
                    torch.testing.assert_close(predict_original(restored, batch.x,
                                                               batch.target_scaler)["quantiles"],
                                               prediction["quantiles"])

    def test_metadata_and_scale_mismatches_are_rejected(self):
        batch = self.batch()
        batch.target_times[0][0] += timedelta(hours=1)
        with self.assertRaises(ValueError):
            batch.validate()
        batch = self.batch()
        batch.y_raw = batch.y_raw + 1
        with self.assertRaises(ValueError):
            batch.validate()

    def test_train_only_scaler_and_split_window_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            start = datetime(2020, 1, 1)
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["date", *FEATURES])
                writer.writeheader()
                for t in range(600):
                    # Deliberate validation/test shift must NOT change the train scaler.
                    row = {name: float(t + i + (1000 if t >= 360 else 0))
                           for i, name in enumerate(FEATURES)}
                    writer.writerow({"date": (start + timedelta(hours=t)).isoformat(), **row})
            data = ETTh1Data(path)
            self.assertAlmostEqual(data.target_scaler.mean, 179.5 + 6)
            val = data.make_batch("validation", 3, input_length=96, horizon=96)
            self.assertEqual(val.origin_ids[0], 359)
            self.assertEqual(val.target_times[0][0], start + timedelta(hours=360))
            self.assertLess(val.target_times[-1][-1], start + timedelta(hours=480))
            train = data.make_batch("train", 3)
            self.assertLess(train.target_times[-1][-1], start + timedelta(hours=360))


if __name__ == "__main__":
    unittest.main()
