import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

from forecasting.data import ETTh1Data, FEATURES
from forecasting.distributions import mixture_moments, mixture_quantiles
from forecasting.metrics import interval_scores, metric_arrays, paired_block_bootstrap, risk_retention
from forecasting.training import fit_model, predict_dataset
from forecasting.engine import load_checkpoint
from forecasting.windows import WindowDataset, audit_data, volatility_groups


def fixture_csv(path):
    start = datetime(2020, 1, 1)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", *FEATURES])
        writer.writeheader()
        for t in range(600):
            writer.writerow({"date": (start+timedelta(hours=t)).isoformat(),
                             **{name: 5+i+np.sin(t/12+i)+t/1000 for i, name in enumerate(FEATURES)}})


class PipelineTests(unittest.TestCase):
    def test_mixture_single_and_identical_components_match_gaussian(self):
        means = np.array([[[2., -1.]]])
        variances = np.array([[[4., .25]]])
        expected = means[0, ..., None]+np.sqrt(variances[0, ..., None])*np.array(
            [NormalDist().inv_cdf(p) for p in (.05, .5, .95)])
        np.testing.assert_allclose(mixture_quantiles(means, variances), expected, atol=1e-10)
        np.testing.assert_allclose(mixture_quantiles(np.repeat(means, 3, axis=0),
                                                    np.repeat(variances, 3, axis=0)), expected, atol=1e-10)

    def test_mixture_quantiles_satisfy_cdf_and_variance_decomposition(self):
        means = np.array([[0.], [2.]])
        variances = np.array([[.5], [.5]])
        moments = mixture_moments(means, variances)
        self.assertAlmostEqual(moments["variance"][0], 1.5)
        q = mixture_quantiles(means, variances)[0]
        self.assertAlmostEqual(q[1], 1.)
        for value, p in zip(q, (.05, .5, .95)):
            cdf = sum(NormalDist(mu, np.sqrt(.5)).cdf(value) for mu in (0., 2.))/2
            self.assertAlmostEqual(cdf, p, places=10)
        with self.assertRaises(ValueError):
            mixture_quantiles(means, -variances)

    def test_interval_score_and_metric_values(self):
        q = np.array([[0., 1., 2.]])
        self.assertAlmostEqual(interval_scores(np.array([3.]), q)[0], 22.)
        values = metric_arrays(np.array([3.]), q)
        self.assertEqual(values["coverage90"][0], 0)
        self.assertEqual(values["mae"][0], 2)
        self.assertEqual(values["width"][0], 2)

    def test_retention_uses_uncertainty_not_truth(self):
        rows = risk_retention(np.array([1., 2., 3., 4.]), np.array([4., 3., 2., 1.]),
                               [.5, 1.], np.random.default_rng(0), 200)
        self.assertEqual(rows[0]["mae_retained"], 3.5)
        self.assertEqual(rows[1]["mae_retained"], 2.5)
        self.assertEqual(rows[1]["random_retention_mean"], 2.5)

    def test_block_bootstrap_keeps_paired_constant_difference(self):
        result = paired_block_bootstrap(np.full((3, 200), -2.), np.random.default_rng(0), 24, 30)
        self.assertEqual(result["mean_difference"], -2.)
        self.assertEqual(result["p025"], -2.)
        self.assertEqual(result["p975"], -2.)

    def test_all_window_boundaries_and_seasonal_no_future_access(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fixture.csv"
            fixture_csv(path)
            data = ETTh1Data(path)
            audit = audit_data(data, require_pinned_hash=False)
            self.assertTrue(all(all(v["checks"].values()) for v in audit["window_audits"].values()))
            val = WindowDataset(data, "validation")
            self.assertEqual(val.origins[0], 359)
            self.assertEqual(val.origins[-1]+96, 479)
            naive = val.seasonal_naive()
            target = data.raw[:, -1].numpy()
            self.assertEqual(naive[0, 0], target[336])
            self.assertEqual(naive[0, 23], target[359])
            np.testing.assert_array_equal(naive[:, :24], naive[:, 24:48])
            with self.assertRaises(ValueError):
                audit_data(data, require_pinned_hash=True)

    def test_volatility_is_causal_and_threshold_uses_training_origins(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fixture.csv"
            fixture_csv(path)
            data = ETTh1Data(path)
            train = WindowDataset(data, "train")
            before = volatility_groups(data, train.origins)
            expected = np.diff(data.raw[277:301, -1].double().numpy()).std(ddof=0)
            self.assertAlmostEqual(before.values[300], expected)
            data.raw[360:, -1] += torch.arange(240.)*100
            after = volatility_groups(data, train.origins)
            self.assertEqual(before.threshold, after.threshold)
            np.testing.assert_array_equal(before.values[:360], after.values[:360])

    def test_full_epoch_checkpoint_and_all_validation_origins(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fixture.csv"
            fixture_csv(path)
            data = ETTh1Data(path)
            config = {
                "model": {"input_length": 8, "n_features": 7, "horizon": 3,
                          "patch_length": 2, "d_model": 8, "n_heads": 2, "n_layers": 1,
                          "dim_feedforward": 16, "dropout": 0., "variance_floor": 1e-6},
                "training": {"batch_size": 64, "max_epochs": 2, "patience": 2,
                             "min_improvement": 1e-5, "learning_rate": .001,
                             "weight_decay": 1e-4, "max_grad_norm": 1.,
                             "shuffle_train_windows": True, "deterministic_algorithms": True},
                "data": {"stride": 1},
            }
            run = Path(folder)/"fit"
            result = fit_model("quantile", 0, data, config, run, torch.device("cpu"))
            self.assertEqual(result["status"], "complete")
            model, metadata = load_checkpoint(run/"best.pt")
            self.assertGreater(metadata["completed_optimizer_steps"], 1)
            self.assertFalse(result["test_used_for_selection"])
            validation = WindowDataset(data, "validation", 8, 3)
            predictions = predict_dataset(model, validation, 64)
            self.assertEqual(len(predictions["origin_id"]), len(validation))
            self.assertEqual(len(validation), 118)  # Includes the non-full final batch.
            with (run/"history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            scores = [float(row["validation_interval_score"]) for row in history]
            self.assertAlmostEqual(result["best_validation_interval_score"], min(scores))
            self.assertEqual(json.loads((run/"status.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
