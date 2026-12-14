"""Tests for the seasonal interval evaluation and ETTh1 retention figures."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.evaluate_etth1 import LOCAL, seasonal_offsets
from scripts.make_figures import plot_etth1_retention, read_csv


class ETTh1EvaluationTests(unittest.TestCase):
    def test_seasonal_offsets_use_signed_errors_at_each_horizon(self):
        train = SimpleNamespace(
            split="train",
            raw_targets=lambda: np.array([[9, 12], [13, 17], [11, 19]]),
            seasonal_naive=lambda period: np.array([[10, 20], [10, 20], [10, 20]]),
        )
        np.testing.assert_allclose(seasonal_offsets(train), [[-.8, -7.5], [2.8, -1.2]])

    def test_calibration_excludes_validation_and_test(self):
        for split in ("validation", "test"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                seasonal_offsets(SimpleNamespace(split=split))

    def test_retention_plot_uses_only_recorded_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            figures = Path(folder) / "figures"
            plot_etth1_retention(read_csv(LOCAL / "risk_retention.csv"),
                                 read_csv(LOCAL / "main_results.csv"), figures)
            for suffix, signature in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
                with (figures / f"etth1_risk_retention.{suffix}").open("rb") as file:
                    self.assertEqual(file.read(4), signature)


if __name__ == "__main__":
    unittest.main()
