"""A complete tiny-data execution verifies the final artifacts without using real test data."""

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import torch

from forecasting.data import ETTh1Data
from forecasting.evaluation import evaluate_experiment
from forecasting.training import fit_model
from tests.test_pipeline import fixture_csv


class EvaluationTests(unittest.TestCase):
    def test_complete_evaluation_and_baseline_interval_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture_csv(root/"fixture.csv")
            data = ETTh1Data(root/"fixture.csv")
            config = {
                "model": {"input_length": 96, "n_features": 7, "horizon": 96,
                          "patch_length": 16, "d_model": 8, "n_heads": 2, "n_layers": 1,
                          "dim_feedforward": 16, "dropout": 0., "variance_floor": 1e-6},
                "training": {"batch_size": 64, "max_epochs": 1, "patience": 1,
                             "min_improvement": 1e-5, "learning_rate": .001,
                             "weight_decay": 1e-4, "max_grad_norm": 1.,
                             "shuffle_train_windows": True, "deterministic_algorithms": True},
                "data": {"stride": 1, "volatility_history_hours": 24, "volatility_training_quantile": .8},
                "repetitions": [{"repeat": 0, "quantile_seed": 0, "gaussian_member_seeds": [0, 1, 2]},
                                {"repeat": 1, "quantile_seed": 3, "gaussian_member_seeds": [3, 4, 5]}],
                "evaluation": {"report_horizons": [1, 24, 96], "ensemble_sizes": [2, 3],
                               "retained_fractions": [.2, 1.], "random_retention_repeats": 2,
                               "bootstrap_repeats": 4, "bootstrap_block_hours": [4, 8],
                               "analysis_seed": 0, "latency_batch_size": 4, "latency_repeats": 2},
            }
            output = root/"experiment"
            device = torch.device("cpu")
            for rep in config["repetitions"]:
                seed = rep["quantile_seed"]
                fit_model("quantile", seed, data, config, output/"fits"/f"Q_s{seed}", device)
                for seed in rep["gaussian_member_seeds"]:
                    fit_model("gaussian", seed, data, config, output/"fits"/f"G_s{seed}", device)
            evaluate_experiment(output, data, config, device)
            record = json.loads((output/"evaluation_complete.json").read_text())
            self.assertEqual(record["independent_training_repetitions"], 2)
            self.assertEqual(record["test_origins"], 25)
            self.assertEqual(record["variants"], 8)
            with (output/"main_results.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 18)
            baselines = [r for r in rows if r["method"] in ("seasonal_naive", "persistence")]
            self.assertTrue(all(r["coverage90_mean"] == "" for r in baselines))
            self.assertTrue(all(r["n_repetitions"] == "1" for r in baselines))
            with gzip.open(output/"predictions_test_h1_h24_h96.csv.gz", "rt") as handle:
                predictions = list(csv.DictReader(handle))
            self.assertEqual(len(predictions), (8+2)*25*3)
            baseline_predictions = [r for r in predictions if r["method"] == "seasonal_naive"]
            self.assertTrue(all(r["q05"] == "" and r["q50"] == "" and r["q95"] == ""
                                and r["point_forecast"] != "" for r in baseline_predictions))
            self.assertTrue((output/"tables/main_results.tex").exists())
            self.assertTrue((output/"figures/risk_retention.pdf").exists())
            self.assertTrue((output/"etth1_interval_miss_summary.json").exists())
            # A completed evaluation is kept rather than silently recomputed/replaced.
            previous = (output/"evaluation_complete.json").read_bytes()
            evaluate_experiment(output, data, config, device)
            self.assertEqual(previous, (output/"evaluation_complete.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
