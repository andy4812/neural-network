"""Bias-first evaluation of the fixed last-value-anchoring follow-up."""

import csv
import gzip
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .anchor import load_anchor_checkpoint
from .artifacts import write_csv, write_json
from .export import predict_original
from .metrics import metric_arrays
from .training import predict_dataset
from .windows import WindowDataset


METRICS = ("signed_bias", "absolute_signed_bias", "mae", "coverage90", "width",
           "interval_score", "below_lower", "above_upper")


def bias_metric_rows(method, seed, split, truth, quantiles=None, point=None):
    truth = np.asarray(truth, dtype=np.float64)
    if quantiles is not None:
        quantiles = np.asarray(quantiles, dtype=np.float64)
        point = quantiles[..., 1]
        arrays = metric_arrays(truth, quantiles)
        arrays["below_lower"] = (truth < quantiles[..., 0]).astype(float)
        arrays["above_upper"] = (truth > quantiles[..., 2]).astype(float)
    else:
        point = np.asarray(point, dtype=np.float64)
        arrays = {"mae": np.abs(point-truth)}
    bias = (point-truth).mean(axis=0)  # Positive means overprediction.
    averages = {key: value.mean(axis=0) for key, value in arrays.items()}
    return [{"method": method, "seed": seed, "split": split, "horizon": h+1,
             "n_origins": len(truth),
             **{key: (float(bias[h]) if key == "signed_bias" else
                       float(abs(bias[h])) if key == "absolute_signed_bias" else
                       float(averages[key][h]) if key in averages else None) for key in METRICS}}
            for h in range(truth.shape[1])]


def aggregate_bias_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"], row["split"], row["horizon"]].append(row)
    summary = []
    for (method, split, h), entries in grouped.items():
        row = {"method": method, "split": split, "horizon": h,
               "n_origins": entries[0]["n_origins"], "n_seeds": len(entries)}
        for key in METRICS:
            values = [r[key] for r in entries if r[key] is not None]
            row[key+"_mean"] = float(np.mean(values)) if values else None
            row[key+"_seed_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(row)
    return summary


def primary_decision(summary, split, horizons):
    lookup = {(r["method"], r["horizon"]): r for r in summary if r["split"] == split}
    records = []
    for h in horizons:
        original, candidate, baseline = (lookup[m, h] for m in ("absolute", "relative_anchor", "persistence"))
        records.append({"horizon": h,
                        "absolute_bias_reduced": candidate["absolute_signed_bias_mean"] < original["absolute_signed_bias_mean"],
                        "mae_reduced_vs_original": candidate["mae_mean"] < original["mae_mean"],
                        "mae_lower_than_persistence": candidate["mae_mean"] < baseline["mae_mean"],
                        "candidate_signed_bias": candidate["signed_bias_mean"],
                        "candidate_mae": candidate["mae_mean"]})
    return {"split": split, "preferred_variant": "relative_anchor", "horizons": records,
            "passes_primary_rule_vs_original": all(r["absolute_bias_reduced"] and r["mae_reduced_vs_original"] for r in records),
            "beats_persistence_at_both_primary_horizons": all(r["mae_lower_than_persistence"] for r in records)}


def paired_bias_bootstrap(new_errors, original_errors, block, repeats, rng):
    """Resample paired origin blocks; recompute |mean error|, not mean absolute error."""
    new, old = np.asarray(new_errors, dtype=np.float64), np.asarray(original_errors, dtype=np.float64)
    if new.shape != old.shape or new.ndim != 2 or not np.isfinite(new).all() or not np.isfinite(old).all():
        raise ValueError("Require finite matching [seeds,origins] errors")
    n = new.shape[1]
    if not 1 <= block <= n or repeats < 2:
        raise ValueError("Invalid resampling settings")
    def calculate(a, b):
        return np.array([(a-b).mean(),
                         np.abs(a.mean(axis=1)).mean()-np.abs(b.mean(axis=1)).mean(),
                         np.abs(a).mean()-np.abs(b).mean()])
    estimates = []
    for _ in range(repeats):
        starts = rng.integers(0, n, size=int(np.ceil(n/block)))
        indices = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
        estimates.append(calculate(new[:, indices], old[:, indices]))
    estimates = np.stack(estimates)
    values = calculate(new, old)
    return [{"metric": name, "difference": float(values[i]),
             "p025": float(np.quantile(estimates[:, i], .025)),
             "p975": float(np.quantile(estimates[:, i], .975)),
             "block_hours": block, "bootstrap_repeats": repeats,
             "note": "Exploratory; conditional on these three fits; circular time-block sensitivity, not independent confirmation"}
            for i, name in enumerate(("signed_bias", "absolute_signed_bias", "mae"))]


def _plots(output, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(output.parents[1]/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"absolute": "Original Gaussian", "output_anchor": "Output anchor only",
             "relative_anchor": "Relative-history + anchor", "persistence": "Persistence"}
    colors = {"absolute": "#D55E00", "output_anchor": "#0072B2",
              "relative_anchor": "#009E73", "persistence": "#333333"}
    directory = output/"figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .15, "pdf.fonttype": 42})
    for split in ("validation", "test"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
        for axis, key, ylabel in zip(axes, ("signed_bias", "mae"),
                                     ("Mean prediction - observation (OT units)", "MAE (OT units)")):
            for method in names:
                records = sorted([r for r in summary if r["method"] == method and r["split"] == split],
                                 key=lambda r: r["horizon"])
                h = [r["horizon"] for r in records]
                mean = np.array([r[key+"_mean"] for r in records])
                std = np.array([r[key+"_seed_std"] or 0 for r in records])
                axis.plot(h, mean, label=names[method], color=colors[method],
                          ls="--" if method == "persistence" else "-")
                if method != "persistence":
                    axis.fill_between(h, mean-std, mean+std, color=colors[method], alpha=.12)
            axis.set(xlabel="Forecast horizon (hours)", ylabel=ylabel)
            if key == "signed_bias":
                axis.axhline(0, color="black", lw=.7)
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{split.capitalize()} comparison; exploratory follow-up; shading = training-seed SD", fontsize=10)
        fig.tight_layout()
        fig.savefig(directory/f"{split}_bias_mae.pdf", bbox_inches="tight")
        fig.savefig(directory/f"{split}_bias_mae.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, key, ylabel in zip(axes, ("coverage90", "interval_score"), ("90% interval coverage", "Interval score")):
        for method in ("absolute", "output_anchor", "relative_anchor"):
            records = sorted([r for r in summary if r["method"] == method and r["split"] == "test"],
                             key=lambda r: r["horizon"])
            axis.plot([r["horizon"] for r in records], [r[key+"_mean"] for r in records],
                      label=names[method], color=colors[method])
        axis.set(xlabel="Forecast horizon (hours)", ylabel=ylabel)
    axes[0].axhline(.9, color="black", ls=":", lw=1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Bias repair does not guarantee calibrated intervals", fontsize=11)
    fig.tight_layout()
    fig.savefig(directory/"test_interval_quality.pdf", bbox_inches="tight")
    fig.savefig(directory/"test_interval_quality.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_anchor_experiment(output, reference, data, experiment, base_config):
    if (output/"complete.json").exists():
        print("Keeping the completed exploratory comparison.", flush=True)
        return
    validation, test = (WindowDataset(data, split) for split in ("validation", "test"))
    rows, predictions, models, stresses = [], {}, {}, []
    # Validation analysis and translation stress occur BEFORE any new test prediction.
    for variant in experiment["variants"]:
        for seed in experiment["seeds"]:
            directory = output/"fits"/f"{variant}_s{seed}"
            model, checkpoint = load_anchor_checkpoint(directory/"best.pt")
            if checkpoint["training_config"] != base_config or checkpoint["data_sha256"] != data.manifest()["sha256"]:
                raise ValueError("Checkpoint protocol/data mismatch")
            models[variant, seed] = model
            with np.load(directory/"validation_predictions.npz") as archive:
                np.testing.assert_array_equal(archive["origin_id"], validation.origins)
                q = archive["quantiles"]
            rows.extend(bias_metric_rows(variant, seed, "validation", validation.raw_targets(), q))
            x = torch.stack([validation[i]["x"] for i in range(8)])
            shifted = x.clone()
            shifted[:, :, -1] += 5/data.target_scaler.std
            a, b = (predict_original(model, value, data.target_scaler) for value in (x, shifted))
            mean_error = float((b["mean"]-a["mean"]-5).abs().max())
            variance_error = float((b["variance"]-a["variance"]).abs().max())
            if variant == "relative_anchor" and (mean_error > 1e-3 or variance_error > 1e-3):
                raise AssertionError("Relative-history anchor violated the OT-translation contract")
            stresses.append({"variant": variant, "seed": seed, "shift_raw_OT_units": 5.,
                             "max_shift_equivariance_error": mean_error,
                             "max_variance_change": variance_error, "uses_future_labels": False,
                             "interpretation": "Synthetic algebraic stress on validation histories, not real shifted-data accuracy"})
    persistence_val = np.repeat(data.raw[validation.origins, -1].double().numpy()[:, None], 96, axis=1)
    rows.extend(bias_metric_rows("persistence", "deterministic", "validation",
                                validation.raw_targets(), point=persistence_val))
    val_summary = aggregate_bias_rows(rows)
    write_csv(output/"validation_summary.csv", val_summary)
    write_csv(output/"translation_stress.csv", stresses)
    decision = primary_decision(val_summary, "validation", experiment["primary_horizons"])
    decision["recorded_before_new_test_inference_utc"] = datetime.now(timezone.utc).isoformat()
    decision["exploratory_post_previous_test"] = True
    write_json(output/"decision_before_test.json", decision)
    hashes = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((output/"fits").glob("*/best.pt"))}
    lock_path = output/"test_checkpoint_lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text())["checkpoint_sha256"] != hashes:
        raise ValueError("Follow-up checkpoints changed after test inference began")
    write_json(lock_path, {"checkpoint_sha256": hashes, "exploratory_reused_test_partition": True})

    archives = output/"predictions"
    archives.mkdir(exist_ok=True)
    replay = []
    for variant in experiment["variants"]:
        for seed in experiment["seeds"]:
            prediction = predict_dataset(models[variant, seed], test, base_config["training"]["batch_size"])
            np.testing.assert_array_equal(prediction["origin_id"], test.origins)
            np.savez_compressed(archives/f"{variant}_s{seed}_test.npz", **prediction)
            predictions[variant, seed] = prediction
            rows.extend(bias_metric_rows(variant, seed, "test", test.raw_targets(), prediction["quantiles"]))
            if variant == "absolute":
                with np.load(reference/"predictions"/f"G_s{seed}_test.npz") as original:
                    np.testing.assert_array_equal(original["origin_id"], prediction["origin_id"])
                    np.testing.assert_allclose(original["quantiles"], prediction["quantiles"], atol=1e-4, rtol=1e-5)
                    replay.append({"seed": seed, "max_test_prediction_difference":
                                   float(np.max(np.abs(original["quantiles"]-prediction["quantiles"])))})
    persistence = np.repeat(data.raw[test.origins, -1].double().numpy()[:, None], 96, axis=1)
    truth = test.raw_targets().astype(np.float64)
    rows.extend(bias_metric_rows("persistence", "deterministic", "test", truth, point=persistence))
    summary = aggregate_bias_rows(rows)
    write_csv(output/"metrics_by_run.csv", rows)
    write_csv(output/"metrics_summary.csv", summary)
    main = [r for r in summary if r["horizon"] in experiment["report_horizons"]]
    write_csv(output/"comparison_h1_h24_h96.csv", main)
    write_csv(output/"test_control_replay.csv", replay)
    write_json(output/"test_descriptive_check.json", primary_decision(summary, "test", experiment["primary_horizons"]))

    bootstrap = []
    for old_method in ("absolute", "persistence"):
        for h in experiment["primary_horizons"]:
            new_errors = np.stack([predictions["relative_anchor", seed]["quantiles"][:, h-1, 1]-truth[:, h-1]
                                   for seed in experiment["seeds"]])
            old_errors = np.stack([(predictions[old_method, seed]["quantiles"][:, h-1, 1]
                                    if old_method != "persistence" else persistence[:, h-1])-truth[:, h-1]
                                   for seed in experiment["seeds"]])
            for block in experiment["bootstrap_block_hours"]:
                rng = np.random.default_rng(experiment["analysis_seed"]+h+block)
                bootstrap.extend({"comparison": "relative_anchor minus "+old_method, "horizon": h, **r}
                                 for r in paired_bias_bootstrap(new_errors, old_errors, block,
                                                               experiment["bootstrap_repeats"], rng))
    write_csv(output/"paired_block_bootstrap.csv", bootstrap)
    export_count = 0
    fields = ("method", "seed", "origin_id", "origin_time", "target_time", "horizon",
              "y_true", "point_forecast", "q05", "q50", "q95")
    with gzip.open(output/"comparison_predictions.csv.gz", "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, seed in [*predictions, ("persistence", "deterministic")]:
            for i, origin in enumerate(test.origins):
                for h in experiment["report_horizons"]:
                    row = {"method": method, "seed": seed, "origin_id": int(origin),
                           "origin_time": data.times[origin].isoformat(sep=" "),
                           "target_time": data.times[origin+h].isoformat(sep=" "),
                           "horizon": h, "y_true": float(truth[i, h-1])}
                    if method == "persistence":
                        row["point_forecast"] = float(persistence[i, h-1])
                    else:
                        q = predictions[method, seed]["quantiles"][i, h-1]
                        row.update(point_forecast=float(q[1]), q05=float(q[0]), q50=float(q[1]), q95=float(q[2]))
                    writer.writerow(row)
                    export_count += 1
    _plots(output, summary)
    write_json(output/"complete.json", {
        "status": "complete", "exploratory_post_test": True, "fresh_holdout_confirmation": False,
        "models_trained": 9, "paired_seeds": experiment["seeds"], "test_origins": len(test),
        "csv_rows": export_count, "all_original_controls_reproduced": True,
        "all_variants_same_parameter_count": True, "only_validation_selected_checkpoints": True,
        "preferred_variant_fixed_in_protocol": "relative_anchor",
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
