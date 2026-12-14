"""Evaluate ETTh1 seasonal intervals alongside the local Transformer runs."""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from forecasting.artifacts import write_csv
from forecasting.data import ETTh1Data
from forecasting.metrics import metric_arrays
from forecasting.windows import WindowDataset, audit_data, volatility_groups
from scripts.make_figures import CORE, read_csv
from scripts.publication import publish

RESULTS = ROOT / "results"
LOCAL = ROOT / "runs/project_v1"
HOURS = (1, 24, 96)
METRICS = ("mae", "coverage90", "width", "interval_score")


def seasonal_offsets(train):
    """Fit one pair of signed-error quantiles per lead time in original OT units."""
    if train.split != "train":
        raise ValueError("Only training windows may calibrate the seasonal intervals")
    residuals = train.raw_targets().astype(float) - train.seasonal_naive(period=24)
    return np.quantile(residuals, [.05, .95], axis=0)


def seasonal_scores(dataset, offsets, groups):
    point = dataset.seasonal_naive(period=24).astype(float)
    q = np.stack((point + offsets[0], point, point + offsets[1]), axis=-1)
    y = dataset.raw_targets()
    scores = metric_arrays(y, q)
    labels = groups.labels(dataset.origins)
    rows = []
    for h in HOURS:
        j = h - 1
        for group in ("all", "ordinary", "high"):
            mask = np.ones(len(y), dtype=bool) if group == "all" else labels == group
            rows.append(dict(split=dataset.split, method="seasonal_naive", horizon=h,
                             regime=group, n_origins=int(mask.sum()), n_repetitions=1,
                             **{k: scores[k][mask, j].mean() for k in METRICS}))
    return rows


def main_table(seasonal, test_windows, local=LOCAL):
    # Reproduce the local point-only score using its original float32 reduction.
    old_mae = np.abs(test_windows.raw_targets() - test_windows.seasonal_naive()).mean(axis=0)
    table = [r for r in seasonal if r["regime"] == "all"]
    for r in read_csv(local / "main_results.csv"):
        h = int(r["horizon"])
        if h not in HOURS or r["regime"] != "all":
            continue
        if r["method"] == "seasonal_naive":
            # Check the same origins and original-scale point forecast as the local experiment.
            reference = next(s for s in table if s["horizon"] == h)
            np.testing.assert_allclose(old_mae[h-1], float(r["mae_mean"]), atol=1e-7)
            np.testing.assert_allclose(reference["mae"], old_mae[h-1], atol=1e-5)
        if r["method"] in CORE:
            table.append(dict(split="test", method=r["method"], horizon=h, regime="all",
                              n_origins=int(r["n_origins"]), n_repetitions=int(r["n_repetitions"]),
                              **{k: float(r[k+"_mean"]) for k in METRICS}))
    validate_comparison(table)
    return sorted(table, key=lambda r: r["horizon"])


def validate_comparison(table):
    expected = {(method, h) for method in ("seasonal_naive", *CORE) for h in HOURS}
    actual = {(row["method"], row["horizon"]) for row in table}
    if (actual != expected or len(table) != len(expected)
            or any(row["n_origins"] != 3389 or row["split"] != "test"
                   or row["regime"] != "all" for row in table)):
        raise ValueError("Expected one row per method and horizon on all 3,389 test origins")


def build(local, results):
    data = ETTh1Data(ROOT / "data" / "ETTh1.csv")
    audit_data(data)
    train = WindowDataset(data, "train")
    groups = volatility_groups(data, train.origins)
    offsets = seasonal_offsets(train)
    validation = seasonal_scores(WindowDataset(data, "validation"), offsets, groups)
    test_windows = WindowDataset(data, "test")
    test = seasonal_scores(test_windows, offsets, groups)
    table = main_table(test, test_windows, local)
    write_csv(results / "etth1_seasonal_scores.csv", validation + test)
    write_csv(results / "etth1_model_comparison.csv", table)


def main():
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".eval-") as folder:
        output = Path(folder)
        build(LOCAL, output)
        publish([(path, RESULTS/path.name) for path in output.iterdir()])
    print("Saved the seasonal evaluation and ETTh1 comparison in results/.")


if __name__ == "__main__":
    main()
