"""Fixed-design ETTh2 evaluation and paired cross-dataset replication summaries."""

import csv
import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .anchor import load_anchor_checkpoint
from .anchor_analysis import aggregate_bias_rows, bias_metric_rows, paired_bias_bootstrap, primary_decision
from .artifacts import write_csv, write_json
from .training import predict_dataset
from .windows import WindowDataset


def seed_stability(rows, dataset, split, seeds=(0, 3, 6), horizons=(24, 96)):
    lookup = {(r["method"], str(r["seed"]), int(r["horizon"])): r for r in rows if r["split"] == split}
    pairs, summary = [], []
    for h in horizons:
        current = []
        baseline = lookup["persistence", "deterministic", h]
        for seed in seeds:
            old, new = (lookup[m, str(seed), h] for m in ("absolute", "relative_anchor"))
            mae_change = float(new["mae"])-float(old["mae"])
            bias_change = float(new["absolute_signed_bias"])-float(old["absolute_signed_bias"])
            record = {"dataset": dataset, "split": split, "horizon": h, "seed": seed,
                      "original_mae": float(old["mae"]), "relative_mae": float(new["mae"]),
                      "persistence_mae": float(baseline["mae"]),
                      "original_signed_bias": float(old["signed_bias"]),
                      "relative_signed_bias": float(new["signed_bias"]),
                      "mae_difference": mae_change, "absolute_bias_difference": bias_change,
                      "mae_improved": mae_change < 0, "absolute_bias_improved": bias_change < 0,
                      "both_improved": mae_change < 0 and bias_change < 0,
                      "beats_persistence_mae": float(new["mae"]) < float(baseline["mae"])}
            pairs.append(record)
            current.append(record)
        summary.append({"dataset": dataset, "split": split, "horizon": h, "paired_seeds": len(seeds),
                        "mae_improved_seeds": sum(r["mae_improved"] for r in current),
                        "absolute_bias_improved_seeds": sum(r["absolute_bias_improved"] for r in current),
                        "both_improved_seeds": sum(r["both_improved"] for r in current),
                        "beats_persistence_mae_seeds": sum(r["beats_persistence_mae"] for r in current),
                        "strict_stability_at_horizon": all(r["both_improved"] for r in current)})
    return pairs, summary


def _plots(output, summaries):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = output/"figures"
    directory.mkdir(exist_ok=True)
    names = {"absolute": "Original Gaussian", "relative_anchor": "Relative-history + anchor", "persistence": "Persistence"}
    colors = {"absolute": "#D55E00", "relative_anchor": "#009E73", "persistence": "#333333"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .15, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, dataset in enumerate(("ETTh1", "ETTh2")):
        for axis, metric, ylabel in zip(axes[i], ("signed_bias", "mae"),
                                        ("Signed bias", "MAE")):
            for method in names:
                selected = sorted([r for r in summaries if r["dataset"] == dataset and r["split"] == "test"
                                   and r["method"] == method], key=lambda r: int(r["horizon"]))
                h = [int(r["horizon"]) for r in selected]
                mean = np.array([float(r[metric+"_mean"]) for r in selected])
                std = np.array([float(r[metric+"_seed_std"] or 0) for r in selected])
                axis.plot(h, mean, label=names[method], color=colors[method],
                          ls="--" if method == "persistence" else "-")
                if method != "persistence":
                    axis.fill_between(h, mean-std, mean+std, color=colors[method], alpha=.12)
            if metric == "signed_bias":
                axis.axhline(0, color="black", lw=.7)
            axis.set(title=dataset, xlabel="Forecast horizon (hours)", ylabel=ylabel+" (dataset OT units)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Same settings and seeds, fitted separately; shading = training-seed SD", fontsize=11)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(directory/("cross_dataset_bias_mae."+suffix), bbox_inches="tight", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, metric, ylabel in zip(axes, ("coverage90", "interval_score"),
                                    ("90% interval coverage", "Interval score (ETTh2 OT units)")):
        for method in ("absolute", "relative_anchor"):
            selected = sorted([r for r in summaries if r["dataset"] == "ETTh2" and r["split"] == "test"
                               and r["method"] == method], key=lambda r: int(r["horizon"]))
            axis.plot([int(r["horizon"]) for r in selected], [float(r[metric+"_mean"]) for r in selected],
                      label=names[method], color=colors[method])
        axis.set(xlabel="Forecast horizon (hours)", ylabel=ylabel)
    axes[0].axhline(.9, color="black", ls=":", lw=1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("ETTh2 interval quality under the fixed ETTh1-derived design", fontsize=10)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(directory/("etth2_interval_quality."+suffix), bbox_inches="tight", dpi=180)
    plt.close(fig)


def evaluate_etth2(output, data, experiment, base, root):
    if (output/"complete.json").exists():
        print("Keeping the completed ETTh2 replication.", flush=True)
        return
    rows, models, predictions = [], {}, {}
    validation, test = (WindowDataset(data, split) for split in ("validation", "test"))
    for variant in experiment["variants"]:
        for seed in experiment["seeds"]:
            directory = output/"fits"/f"{variant}_s{seed}"
            model, checkpoint = load_anchor_checkpoint(directory/"best.pt")
            if (checkpoint["training_config"] != base or checkpoint.get("dataset") != "ETTh2"
                    or checkpoint["data_sha256"] != data.manifest()["sha256"]):
                raise ValueError("Checkpoint/data/config mismatch")
            models[variant, seed] = model
            with np.load(directory/"validation_predictions.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["origin_id"], validation.origins)
                rows.extend(bias_metric_rows(variant, seed, "validation", validation.raw_targets(), archive["quantiles"]))
    persistence_val = np.repeat(data.raw[validation.origins, -1].double().numpy()[:, None], 96, axis=1)
    rows.extend(bias_metric_rows("persistence", "deterministic", "validation",
                                validation.raw_targets(), point=persistence_val))
    val_summary = aggregate_bias_rows(rows)
    write_csv(output/"validation_summary.csv", val_summary)
    decision = primary_decision(val_summary, "validation", experiment["primary_horizons"])
    decision.update(recorded_utc=datetime.now(timezone.utc).isoformat(),
                    ETTh2_test_inference_started=False, no_model_or_hyperparameter_changes_follow_this_check=True)
    write_json(output/"validation_check_before_test.json", decision)
    hashes = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((output/"fits").glob("*/best.pt"))}
    lock = output/"test_checkpoint_lock.json"
    if lock.exists() and json.loads(lock.read_text())["checkpoint_sha256"] != hashes:
        raise ValueError("Weights changed after ETTh2 test evaluation began")
    if not lock.exists():
        write_json(lock, {"started_utc": datetime.now(timezone.utc).isoformat(),
                          "checkpoint_sha256": hashes, "dataset": "ETTh2"})
    archive_dir = output/"predictions"
    archive_dir.mkdir(exist_ok=True)
    truth = test.raw_targets().astype(np.float64)
    for variant in experiment["variants"]:
        for seed in experiment["seeds"]:
            prediction = predict_dataset(models[variant, seed], test, base["training"]["batch_size"])
            np.testing.assert_array_equal(prediction["origin_id"], test.origins)
            np.savez_compressed(archive_dir/f"{variant}_s{seed}_test.npz", **prediction)
            predictions[variant, seed] = prediction
            rows.extend(bias_metric_rows(variant, seed, "test", truth, prediction["quantiles"]))
    baseline = np.repeat(data.raw[test.origins, -1].double().numpy()[:, None], 96, axis=1)
    rows.extend(bias_metric_rows("persistence", "deterministic", "test", truth, point=baseline))
    for row in rows:
        row["dataset"] = "ETTh2"
    summary = aggregate_bias_rows(rows)
    for row in summary:
        row["dataset"] = "ETTh2"
    write_csv(output/"metrics_by_run.csv", rows)
    write_csv(output/"metrics_summary.csv", summary)
    write_csv(output/"comparison_h1_h24_h96.csv", [r for r in summary if r["horizon"] in experiment["report_horizons"]])
    write_json(output/"test_mean_check.json", primary_decision(summary, "test", experiment["primary_horizons"]))

    etth1 = root/experiment["etth1_results"]
    with (etth1/"metrics_by_run.csv").open() as handle:
        previous_rows = [r for r in csv.DictReader(handle) if r["method"] in (*experiment["variants"], "persistence")]
    with (etth1/"metrics_summary.csv").open() as handle:
        previous_summary = [r for r in csv.DictReader(handle) if r["method"] in (*experiment["variants"], "persistence")]
    for row in previous_summary:
        row["dataset"] = "ETTh1"
    pairs, stability = [], []
    for dataset, records in (("ETTh1", previous_rows), ("ETTh2", rows)):
        for split in ("validation", "test"):
            p, s = seed_stability(records, dataset, split, experiment["seeds"], experiment["primary_horizons"])
            pairs.extend(p)
            stability.extend(s)
    write_csv(output/"paired_seed_results.csv", pairs)
    write_csv(output/"stability_by_dataset.csv", stability)
    both = [{**r} for r in previous_summary]+summary
    write_csv(output/"cross_dataset_comparison.csv", [r for r in both if int(r["horizon"]) in experiment["report_horizons"]])

    bootstrap = []
    for comparator in ("absolute", "persistence"):
        for h in experiment["primary_horizons"]:
            new = np.stack([predictions["relative_anchor", seed]["quantiles"][:, h-1, 1]-truth[:, h-1]
                            for seed in experiment["seeds"]])
            old = np.stack([(predictions[comparator, seed]["quantiles"][:, h-1, 1] if comparator != "persistence"
                             else baseline[:, h-1])-truth[:, h-1] for seed in experiment["seeds"]])
            for block in experiment["bootstrap_block_hours"]:
                rng = np.random.default_rng(experiment["analysis_seed"]+h+block)
                for record in paired_bias_bootstrap(new, old, block, experiment["bootstrap_repeats"], rng):
                    record["note"] = "ETTh2 fixed-design replication; conditional on these fits; circular time-block sensitivity under nonstationarity"
                    bootstrap.append({"dataset": "ETTh2", "comparison": "relative_anchor minus "+comparator,
                                      "horizon": h, **record})
    write_csv(output/"paired_block_bootstrap.csv", bootstrap)
    count = 0
    with gzip.open(output/"comparison_predictions.csv.gz", "wt", newline="") as handle:
        fields = ["dataset", "method", "seed", "origin_id", "origin_time", "target_time", "horizon",
                  "y_true", "point_forecast", "q05", "q50", "q95"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, seed in [*predictions, ("persistence", "deterministic")]:
            for i, origin in enumerate(test.origins):
                for h in experiment["report_horizons"]:
                    row = {"dataset": "ETTh2", "method": method, "seed": seed, "origin_id": int(origin),
                           "origin_time": data.times[origin].isoformat(sep=" "),
                           "target_time": data.times[origin+h].isoformat(sep=" "),
                           "horizon": h, "y_true": float(truth[i, h-1])}
                    if method == "persistence":
                        row["point_forecast"] = float(baseline[i, h-1])
                    else:
                        q = predictions[method, seed]["quantiles"][i, h-1]
                        row.update(point_forecast=float(q[1]), q05=float(q[0]), q50=float(q[1]), q95=float(q[2]))
                    writer.writerow(row)
                    count += 1
    _plots(output, both)
    test_stability = [r for r in stability if r["split"] == "test"]
    write_json(output/"complete.json", {
        "status": "complete", "dataset": "ETTh2", "trained_models": 6,
        "paired_seeds": experiment["seeds"], "test_origins": len(test), "csv_rows": count,
        "same_model_and_training_config_as_ETTh1": True, "ETTh1_weights_transferred": False,
        "scaler_fit": "ETTh2_training_only", "ETTh2_test_used_for_design_or_selection": False,
        "strict_stability_rule_met_on_ETTh2": all(r["strict_stability_at_horizon"] for r in test_stability if r["dataset"] == "ETTh2"),
        "strict_stability_rule_met_on_both_datasets": all(r["strict_stability_at_horizon"] for r in test_stability),
        "stability_details": test_stability,
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": ["Retrained separately on each dataset, not zero-shot transfer",
                        "ETTh1 inspired model design; ETTh2 is a second-dataset replication",
                        "Two ETT records may share calendar/environmental effects; not universal independent-domain evidence",
                        "Seed SD is not a future-data confidence interval; time-block intervals condition on these fits"],
    })
