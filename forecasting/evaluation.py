"""Frozen-checkpoint test evaluation, ablations, block sensitivity and failure records."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .artifacts import write_csv, write_json
from .data import ETTh1Data
from .distributions import mixture_moments, mixture_quantiles
from .engine import load_checkpoint, synchronize
from .export import PREDICTION_FIELDS, predict_original
from .metrics import metric_arrays, paired_block_bootstrap, risk_retention
from .training import predict_dataset
from .windows import WindowDataset, volatility_groups


PROBABILISTIC_METHODS = ("quantile", "gaussian_single", "gaussian_ensemble_m2", "gaussian_ensemble_m3")
METRICS = ("mae", "coverage90", "width", "interval_score", "pinball")


def _load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def aggregate_metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["horizon"], row["regime"])].append(row)
    summary = []
    for (method, horizon, regime), records in groups.items():
        entry = {"method": method, "horizon": horizon, "regime": regime,
                 "n_origins": records[0]["n_origins"], "n_repetitions": len(records)}
        for metric in METRICS:
            values = [r[metric] for r in records if r[metric] is not None]
            entry[metric+"_mean"] = float(np.mean(values)) if values else None
            entry[metric+"_seed_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(entry)
    return summary


def _record_metrics(rows, method, repetition, y, quantiles, labels, point_prediction=None):
    if quantiles is not None:
        arrays = metric_arrays(y, quantiles)
    else:
        arrays = {"mae": np.abs(y-point_prediction)}
    for regime in ("all", "ordinary", "high"):
        mask = np.ones(len(y), dtype=bool) if regime == "all" else labels == regime
        if not mask.any():
            continue
        means = {key: value[mask].mean(axis=0) for key, value in arrays.items()}
        for h in range(y.shape[1]):
            rows.append({"method": method, "repeat": repetition, "horizon": h+1,
                         "regime": regime, "n_origins": int(mask.sum()),
                         **{key: float(means[key][h]) if key in means else None for key in METRICS}})


def _latency(model_list, x, scaler, repeats, device):
    def forecast():
        members = [predict_original(model, x, scaler) for model in model_list]
        if len(members) > 1:
            # Include CPU transfer, inverse scaling, and the actual mixture quantile operation.
            return mixture_quantiles(np.stack([p["mean"].numpy() for p in members]),
                                      np.stack([p["variance"].numpy() for p in members]))
        return members[0]["quantiles"]
    for _ in range(3):
        forecast()
    timings = []
    for _ in range(repeats):
        synchronize(device)
        start = perf_counter()
        forecast()
        synchronize(device)
        timings.append((perf_counter()-start)*1000)
    return {"latency_batch_ms_mean": float(np.mean(timings)),
            "latency_batch_ms_p50": float(np.median(timings)),
            "latency_batch_ms_p95": float(np.quantile(timings, .95)),
            "latency_batch_size": len(x), "latency_repeats": repeats,
            "latency_note": "Warm CPU-to-device input, model, inverse scaling and CPU result; ensemble includes CDF inversion; excludes CSV I/O"}


def _export_report_horizons(path, data, dataset, variants, baselines, horizons):
    fields = list(PREDICTION_FIELDS)+["point_forecast", "repeat", "regime", "historical_volatility", "interval_width",
                                      "between_variance"]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        y = dataset.raw_targets()
        for variant in variants:
            for i, origin in enumerate(dataset.origins):
                for h in horizons:
                    q = variant["quantiles"][i, h-1]
                    writer.writerow({
                        "method": variant["method"], "run_id": variant["run_id"],
                        "seed": variant.get("seed", ""), "member_seeds": variant.get("member_seeds", ""),
                        "origin_id": int(origin), "origin_time": data.times[origin].isoformat(sep=" "),
                        "target_time": data.times[origin+h].isoformat(sep=" "), "horizon": h,
                        "y_true": float(y[i, h-1]), "q05": float(q[0]), "q50": float(q[1]),
                        "q95": float(q[2]), "point_forecast": float(q[1]),
                        "repeat": variant["repeat"], "regime": variant["labels"][i],
                        "historical_volatility": float(variant["volatility"][i]),
                        "interval_width": float(q[2]-q[0]),
                        "between_variance": (float(variant["between_variance"][i, h-1])
                                             if "between_variance" in variant else ""),
                    })
        # Baselines remain point forecasts: no fabricated quantiles or interval metrics.
        for method, point in baselines.items():
            for i, origin in enumerate(dataset.origins):
                for h in horizons:
                    writer.writerow({"method": method, "run_id": "deterministic_baseline",
                                     "origin_id": int(origin),
                                     "origin_time": data.times[origin].isoformat(sep=" "),
                                     "target_time": data.times[origin+h].isoformat(sep=" "),
                                     "horizon": h, "y_true": float(y[i, h-1]),
                                     "point_forecast": float(point[i, h-1]), "repeat": "deterministic",
                                     "regime": variants[0]["labels"][i],
                                     "historical_volatility": float(variants[0]["volatility"][i])})


def _case_record(dataset, variants):
    # Predeclared rule: repetition 0, horizon 24, earliest high-volatility M=3 miss.
    selected = next(v for v in variants if v["method"] == "gaussian_ensemble_m3" and v["repeat"] == 0)
    y = dataset.raw_targets()
    j = 23
    q = selected["quantiles"][:, j]
    misses = (y[:, j] < q[:, 0]) | (y[:, j] > q[:, 2])
    high = selected["labels"] == "high"
    candidates = np.flatnonzero(misses & high)
    rule = "earliest high-historical-volatility M=3 interval miss at h=24 in repetition 0"
    if not len(candidates):
        candidates = np.flatnonzero(misses)
        rule = "no high-volatility miss; earliest M=3 interval miss at h=24 in repetition 0"
    if not len(candidates):
        candidates = np.array([0])
        rule = "no h=24 misses; first test origin in repetition 0"
    index = int(candidates[0])
    regime = selected["labels"][index]
    mask = selected["labels"] == regime
    return {
        "selection_rule": rule, "representative_claim": False,
        "origin_index": index, "origin_id": int(dataset.origins[index]),
        "origin_time": dataset.data.times[dataset.origins[index]].isoformat(sep=" "),
        "horizon": 24, "regime": str(regime),
        "subgroup_origins": int(mask.sum()), "subgroup_misses": int(misses[mask].sum()),
        "subgroup_coverage90": float((~misses[mask]).mean()),
        "y_true": float(y[index, j]),
        "methods_same_origin_repeat0": [{
            "method": v["method"], "q05": float(v["quantiles"][index, j, 0]),
            "q50": float(v["quantiles"][index, j, 1]),
            "q95": float(v["quantiles"][index, j, 2]),
        } for v in variants if v["repeat"] == 0],
        "interpretation": "Outcome-selected illustrative miss; quantify all subgroup misses; no causal explanation asserted",
    }


def _latex_tables(output, main_rows, costs):
    names = {"quantile": "Quantile", "gaussian_single": "Gaussian single",
             "gaussian_ensemble_m2": "Ensemble M=2", "gaussian_ensemble_m3": "Ensemble M=3",
             "seasonal_naive": "Seasonal naive", "persistence": "Persistence"}
    def fmt(row, metric):
        value, std = row[metric+"_mean"], row[metric+"_seed_std"]
        if value is None:
            return "--"
        factor = 100 if metric == "coverage90" else 1
        text = f"{value*factor:.2f}"
        if std is not None:
            text += f" $\\pm$ {std*factor:.2f}"
        return text
    lines = ["% Generated from frozen test predictions. Mean +/- training-repeat SD, not a confidence interval.",
             "\\begin{tabular}{lr rrrr}", "\\toprule",
             "Method & $h$ & MAE & Coverage (\\%) & Width & Interval score \\\\", "\\midrule"]
    for row in main_rows:
        cells = [names[row["method"]], str(row["horizon"])]
        cells.extend(fmt(row, k) for k in ("mae", "coverage90", "width", "interval_score"))
        lines.append(" & ".join(cells)+" \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    table_dir = output/"tables"
    table_dir.mkdir(exist_ok=True)
    (table_dir/"main_results.tex").write_text("\n".join(lines)+"\n")
    lines = ["\\begin{tabular}{lrrr}", "\\toprule",
             "Method & Parameters & Fit wall time (s) & Batch latency (ms) \\\\", "\\midrule"]
    for method in PROBABILISTIC_METHODS:
        records = [r for r in costs if r["method"] == method]
        time_mean = np.mean([r["fit_wall_seconds"] for r in records])
        latency = np.mean([r["latency_batch_ms_mean"] for r in records])
        lines.append(f"{names[method]} & {records[0]['parameter_count']} & {time_mean:.2f} & {latency:.2f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (table_dir/"model_cost.tex").write_text("\n".join(lines)+"\n")


def evaluate_experiment(output: Path, data: ETTh1Data, config: dict, device: torch.device):
    if (output/"evaluation_complete.json").exists():
        print("Keeping completed frozen evaluation; existing results were not replaced.", flush=True)
        return
    # Record EXACTLY which selected weights are about to encounter test data.
    checkpoint_hashes = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted((output/"fits").glob("*/best.pt"))}
    lock = output/"test_checkpoint_lock.json"
    if lock.exists() and json.loads(lock.read_text())["checkpoint_sha256"] != checkpoint_hashes:
        raise ValueError("Selected checkpoints changed after test evaluation began")
    if not lock.exists():
        write_json(lock, {"started_utc": datetime.now(timezone.utc).isoformat(),
                          "checkpoint_sha256": checkpoint_hashes})
    spec = config["model"]
    dataset = WindowDataset(data, "test", spec["input_length"], spec["horizon"], config["data"]["stride"])
    training = WindowDataset(data, "train", spec["input_length"], spec["horizon"], config["data"]["stride"])
    volatility = volatility_groups(data, training.origins, config["data"]["volatility_history_hours"],
                                    config["data"]["volatility_training_quantile"])
    labels, y = volatility.labels(dataset.origins), dataset.raw_targets()
    evaluation = config["evaluation"]
    archive_dir = output/"predictions"
    archive_dir.mkdir(exist_ok=True)
    variants, costs = [], []
    latency_x = torch.stack([dataset[i]["x"] for i in
                            range(min(evaluation["latency_batch_size"], len(dataset)))])

    for repetition in config["repetitions"]:
        repeat, q_seed = repetition["repeat"], repetition["quantile_seed"]
        members, member_models, member_statuses = [], [], []
        q_dir = output/"fits"/f"Q_s{q_seed}"
        q_model, q_checkpoint = load_checkpoint(q_dir/"best.pt", device)
        if q_checkpoint["data_sha256"] != data.manifest()["sha256"]:
            raise ValueError("Checkpoint data hash differs")
        q_pred = predict_dataset(q_model, dataset, config["training"]["batch_size"])
        np.savez_compressed(archive_dir/f"Q_s{q_seed}_test.npz", **q_pred)
        q_status = json.loads((q_dir/"status.json").read_text())
        variants.append({"method": "quantile", "repeat": repeat, "run_id": f"Q_s{q_seed}",
                         "seed": q_seed, **q_pred})
        costs.append({"method": "quantile", "repeat": repeat, "n_members": 1,
                      "member_seeds": str(q_seed), "parameter_count": q_status["parameter_count"],
                      "training_seconds": q_status["training_seconds"],
                      "fit_wall_seconds": q_status["fit_wall_seconds_including_validation_and_checkpoint_io"],
                      **_latency([q_model], latency_x, data.target_scaler,
                                 evaluation["latency_repeats"], device)})
        for seed in repetition["gaussian_member_seeds"]:
            directory = output/"fits"/f"G_s{seed}"
            model, checkpoint = load_checkpoint(directory/"best.pt", device)
            if checkpoint["data_sha256"] != data.manifest()["sha256"]:
                raise ValueError("Checkpoint data hash differs")
            prediction = predict_dataset(model, dataset, config["training"]["batch_size"])
            np.savez_compressed(archive_dir/f"G_s{seed}_test.npz", **prediction)
            members.append(prediction)
            member_models.append(model)
            member_statuses.append(json.loads((directory/"status.json").read_text()))
        variants.append({"method": "gaussian_single", "repeat": repeat,
                         "run_id": f"G_s{repetition['gaussian_member_seeds'][0]}",
                         "seed": repetition["gaussian_member_seeds"][0], **members[0]})
        for size in (1, *evaluation["ensemble_sizes"]):
            method = "gaussian_single" if size == 1 else f"gaussian_ensemble_m{size}"
            if size > 1:
                means = np.stack([p["mean"] for p in members[:size]])
                variances = np.stack([p["variance"] for p in members[:size]])
                prediction = {"origin_id": dataset.origins,
                              "quantiles": mixture_quantiles(means, variances),
                              **mixture_moments(means, variances)}
                run_id = f"E{size}_r{repeat}"
                np.savez_compressed(archive_dir/f"{run_id}_test.npz", **prediction)
                variants.append({"method": method, "repeat": repeat, "run_id": run_id,
                                 "member_seeds": "|".join(map(str, repetition["gaussian_member_seeds"][:size])),
                                 **prediction})
            costs.append({"method": method, "repeat": repeat, "n_members": size,
                          "member_seeds": "|".join(map(str, repetition["gaussian_member_seeds"][:size])),
                          "parameter_count": sum(s["parameter_count"] for s in member_statuses[:size]),
                          "training_seconds": sum(s["training_seconds"] for s in member_statuses[:size]),
                          "fit_wall_seconds": sum(s["fit_wall_seconds_including_validation_and_checkpoint_io"]
                                                   for s in member_statuses[:size]),
                          **_latency(member_models[:size], latency_x, data.target_scaler,
                                     evaluation["latency_repeats"], device)})
        print(f"Evaluated fixed test predictions for repetition {repeat}; all methods share origins.", flush=True)

    rows, retention = [], []
    for method_index, variant in enumerate(variants):
        if not np.array_equal(variant["origin_id"], dataset.origins):
            raise AssertionError("Different test origins between methods")
        variant["labels"], variant["volatility"] = labels, volatility.values[dataset.origins]
        _record_metrics(rows, variant["method"], variant["repeat"], y, variant["quantiles"], labels)
        for h in evaluation["report_horizons"]:
            error = np.abs(y[:, h-1]-variant["quantiles"][:, h-1, 1])
            scores = {"width": variant["quantiles"][:, h-1, 2]-variant["quantiles"][:, h-1, 0]}
            if "between_variance" in variant:
                scores["disagreement"] = variant["between_variance"][:, h-1]
            for score_index, (score_name, score) in enumerate(scores.items()):
                rng = np.random.default_rng(evaluation["analysis_seed"]+method_index*1000+h+score_index*100)
                retention.extend({"method": variant["method"], "repeat": variant["repeat"],
                                  "horizon": h, "uncertainty_score": score_name, **record}
                                 for record in risk_retention(error, score, evaluation["retained_fractions"],
                                                              rng, evaluation["random_retention_repeats"]))
    baselines = {"seasonal_naive": dataset.seasonal_naive(),
                 "persistence": np.repeat(data.raw[dataset.origins, -1].numpy()[:, None], spec["horizon"], axis=1)}
    for method, point in baselines.items():
        _record_metrics(rows, method, "deterministic", y, None, labels, point_prediction=point)
    summary = aggregate_metrics(rows)
    main = [r for r in summary if r["horizon"] in evaluation["report_horizons"] and r["regime"] == "all"]
    write_csv(output/"metrics_by_run.csv", rows)
    write_csv(output/"metrics_summary.csv", summary)
    write_csv(output/"main_results.csv", main)
    write_csv(output/"risk_retention.csv", retention)
    write_csv(output/"model_cost.csv", costs)

    # Paired time-block intervals condition on these fitted models. Seed SD is
    # separately reported above; it must not be called a sampling confidence interval.
    lookup = {(v["method"], v["repeat"]): v for v in variants}
    comparisons = [("gaussian_ensemble_m2", "gaussian_single"),
                   ("gaussian_ensemble_m3", "gaussian_single"),
                   ("gaussian_ensemble_m3", "quantile")]
    bootstrap_rows = []
    for comparison_index, (left, right) in enumerate(comparisons):
        for h in evaluation["report_horizons"]:
            for metric_index, metric in enumerate(("mae", "interval_score")):
                differences = []
                for repeat in [r["repeat"] for r in config["repetitions"]]:
                    l = metric_arrays(y[:, h-1], lookup[left, repeat]["quantiles"][:, h-1])[metric]
                    r = metric_arrays(y[:, h-1], lookup[right, repeat]["quantiles"][:, h-1])[metric]
                    differences.append(l-r)
                for block in evaluation["bootstrap_block_hours"]:
                    rng = np.random.default_rng(evaluation["analysis_seed"]+100*comparison_index+h+metric_index)
                    bootstrap_rows.append({"comparison": left+" minus "+right, "horizon": h, "metric": metric,
                                           **paired_block_bootstrap(np.stack(differences), rng, block,
                                                                     evaluation["bootstrap_repeats"])})
    write_csv(output/"paired_block_bootstrap.csv", bootstrap_rows)
    _export_report_horizons(output/"predictions_test_h1_h24_h96.csv.gz", data, dataset,
                            variants, baselines, evaluation["report_horizons"])
    case = _case_record(dataset, variants)
    write_json(output/"etth1_interval_miss_summary.json", case)
    _latex_tables(output, main, costs)
    from .plots import make_figures
    make_figures(output, data, config, summary, retention, variants, dataset, case)
    analysis_hashes = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                       for name in ("evaluation.py", "plots.py", "metrics.py", "distributions.py")}
    write_json(output/"evaluation_complete.json", {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "status": "complete",
        "test_origins": len(dataset), "independent_training_repetitions": len(config["repetitions"]),
        "variants": len(variants), "all_test_predictions_finite": True,
        "prediction_export_horizons": evaluation["report_horizons"],
        "full_96_horizon_archives": str(archive_dir.relative_to(output)),
        "analysis_source_hashes": analysis_hashes,
        "limitations": ["single ETTh1 sensor record", "custom chronological 60/20/20 split",
                        "overlapping and nonstationary time-series windows",
                        "seed SD is not a future-data confidence interval",
                        "time-block intervals condition on these fits and depend on block choice",
                        "historical volatility does not label every future shock",
                        "ensemble disagreement is not exact Bayesian epistemic variance"],
    })
