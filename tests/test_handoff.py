"""Check the Part C evidence against the full export and protect published files."""

import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import evaluate_etth1, make_figures, rebuild


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = rebuild.RUNS / "project_v1"
        cls.case = json.loads((project / "etth1_interval_miss_summary.json").read_text())
        cls.forecasts = make_figures.read_csv(project / "etth1_interval_miss_forecasts.csv")
        cls.export = project / "predictions_test_h1_h24_h96.csv.gz"

    def test_earliest_miss_and_group_counts_from_export(self):
        with gzip.open(self.export, "rt", newline="") as source:
            rows = [r for r in csv.DictReader(source)
                    if r["method"] == "gaussian_ensemble_m3" and r["repeat"] == "0"
                    and r["horizon"] == "24"]
        self.assertEqual(len(rows), 3389)
        self.assertEqual(len({r["origin_id"] for r in rows}), len(rows))
        high = [r for r in rows if r["regime"] == "high"]
        misses = [r for r in high if not float(r["q05"]) <= float(r["y_true"]) <= float(r["q95"])]
        first = min(misses, key=lambda row: row["origin_time"])
        case = self.case
        self.assertEqual(case["regime"], "high")
        self.assertEqual(case["origin_time"], first["origin_time"])
        self.assertEqual(case["origin_id"], int(first["origin_id"]))
        self.assertEqual(case["subgroup_origins"], len(high))
        self.assertEqual(case["subgroup_misses"], len(misses))
        self.assertAlmostEqual(case["subgroup_coverage90"], 1 - len(misses) / len(high))
        _, *series = make_figures.case_series(case, self.forecasts)
        for values, field in zip(series, ("y_true", "q05", "q50", "q95"), strict=True):
            self.assertEqual(values[23], float(first[field]))

    def test_all_three_case_trajectories_match_summary_and_observations(self):
        self.assertEqual(len(self.forecasts), 3 * 96)
        observations = make_figures.read_csv(rebuild.ROOT / "data/ETTh1.csv")
        for method in make_figures.CORE:
            rows = make_figures.selected(self.forecasts, method=method)
            self.assertEqual([int(r["horizon"]) for r in rows], list(range(1, 97)))
            for h, row in enumerate(rows, 1):
                raw = observations[self.case["origin_id"] + h]
                self.assertEqual(row["target_time"], raw["date"])
                self.assertAlmostEqual(float(row["y_true"]), float(raw["OT"]), places=5)
            summary = make_figures.one(self.case["methods_same_origin_repeat0"], method=method)
            for key in ("q05", "q50", "q95"):
                self.assertEqual(float(rows[23][key]), summary[key])

    def test_case_rejects_mismatched_bounds_and_timestamps(self):
        for key in ("q05", "q50", "q95", "y_true", "target_time"):
            rows = [r.copy() for r in self.forecasts]
            row = make_figures.one(rows, method="gaussian_ensemble_m3", horizon=24)
            row[key] = self.case["origin_time"] if key == "target_time" else str(float(row[key]) + .01)
            with self.subTest(key=key), self.assertRaises((AssertionError, ValueError)):
                make_figures.case_series(self.case, rows)

    def test_comparison_rejects_duplicate_or_missing_method_horizon(self):
        rows = make_figures.read_csv(evaluate_etth1.RESULTS / "etth1_model_comparison.csv")
        rows = [dict(r, horizon=int(r["horizon"]), n_origins=int(r["n_origins"])) for r in rows]
        evaluate_etth1.validate_comparison(rows)
        for bad in (rows[:-1], rows[:-1] + [rows[0]], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                evaluate_etth1.validate_comparison(bad)


class RebuildTests(unittest.TestCase):
    def test_gzip_comparison_ignores_header_but_detects_data_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = [Path(folder)/name for name in ("first.gz", "second.gz")]
            first.write_bytes(gzip.compress(b"same", mtime=1))
            second.write_bytes(gzip.compress(b"same", mtime=2))
            self.assertTrue(rebuild.matches_saved(first, second))
            second.write_bytes(gzip.compress(b"changed", mtime=1))
            self.assertFalse(rebuild.matches_saved(first, second))

    def test_failed_validation_blocks_all_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "work"
            (work / "project_v1").mkdir(parents=True)
            (work / "project_v1/missing.csv").write_text("regenerated")
            with (patch.object(rebuild, "RUNS", root / "runs"),
                  patch.object(rebuild, "TABLES", {"project_v1": ("missing.csv",)}),
                  patch.object(evaluate_etth1, "build"),
                  patch.object(make_figures, "build", side_effect=ValueError("validation failed")),
                  patch.object(rebuild, "publish") as publish):
                with self.assertRaisesRegex(ValueError, "validation failed"):
                    rebuild.build_and_publish(work)
                publish.assert_not_called()
