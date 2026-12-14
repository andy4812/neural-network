import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from forecasting.anchor_analysis import bias_metric_rows, paired_bias_bootstrap, primary_decision
from forecasting.anchor_training import fit_anchor
from forecasting.data import ETTh1Data
from forecasting.training import fit_model
from tests.test_pipeline import fixture_csv


class AnchorAnalysisTests(unittest.TestCase):
    def test_signed_bias_does_not_replace_mae(self):
        rows = bias_metric_rows("test", 0, "validation", np.zeros((2, 1)),
                                 point=np.array([[-2.], [2.]]))
        self.assertEqual(rows[0]["signed_bias"], 0)
        self.assertEqual(rows[0]["absolute_signed_bias"], 0)
        self.assertEqual(rows[0]["mae"], 2)

    def test_bootstrap_recomputes_absolute_bias_within_each_seed(self):
        new = np.stack([-np.ones(40), np.ones(40)])
        old = np.zeros_like(new)
        rows = paired_bias_bootstrap(new, old, 4, 10, np.random.default_rng(0))
        self.assertEqual(rows[0]["difference"], 0)
        self.assertEqual(rows[1]["difference"], 1)
        self.assertEqual(rows[1]["p025"], 1)
        self.assertEqual(rows[2]["difference"], 1)

    def test_bias_improvement_alone_does_not_pass_primary_rule(self):
        rows = []
        for h in (24, 96):
            for method, bias, mae in (("absolute", 1., 2.), ("relative_anchor", 0., 3.),
                                      ("persistence", 0., 1.)):
                rows.append({"method": method, "split": "validation", "horizon": h,
                             "absolute_signed_bias_mean": abs(bias), "signed_bias_mean": bias,
                             "mae_mean": mae})
        self.assertFalse(primary_decision(rows, "validation", [24, 96])["passes_primary_rule_vs_original"])

    def test_absolute_trainer_replays_original_validation_control(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture_csv(root/"data.csv")
            data = ETTh1Data(root/"data.csv")
            config = {
                "model": {"input_length": 8, "n_features": 7, "horizon": 3,
                          "patch_length": 2, "d_model": 8, "n_heads": 2, "n_layers": 1,
                          "dim_feedforward": 16, "dropout": .1, "variance_floor": 1e-6},
                "training": {"batch_size": 64, "max_epochs": 2, "patience": 2,
                             "min_improvement": 1e-5, "learning_rate": .001,
                             "weight_decay": 1e-4, "max_grad_norm": 1.,
                             "shuffle_train_windows": True, "deterministic_algorithms": True},
                "data": {"stride": 1},
            }
            device = torch.device("cpu")
            original = fit_model("gaussian", 7, data, config, root/"original", device)
            replay = fit_anchor("absolute", 7, data, config, root/"replay", device)
            self.assertEqual(original["best_epoch"], replay["best_epoch"])
            self.assertEqual(original["best_validation_interval_score"], replay["best_validation_interval_score"])
            with np.load(root/"original/validation_predictions.npz") as a, np.load(root/"replay/validation_predictions.npz") as b:
                np.testing.assert_array_equal(a["quantiles"], b["quantiles"])


if __name__ == "__main__":
    unittest.main()
