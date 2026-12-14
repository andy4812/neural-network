"""Exportable scientific figures from the same quantitative result tables."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("quantile", "gaussian_single", "gaussian_ensemble_m2", "gaussian_ensemble_m3")
NAMES = {"quantile": "Quantile", "gaussian_single": "Gaussian single",
         "gaussian_ensemble_m2": "Ensemble M=2", "gaussian_ensemble_m3": "Ensemble M=3",
         "seasonal_naive": "Seasonal naive", "persistence": "Persistence"}
COLORS = {"quantile": "#0072B2", "gaussian_single": "#D55E00",
          "gaussian_ensemble_m2": "#009E73", "gaussian_ensemble_m3": "#CC79A7",
          "seasonal_naive": "#777777", "persistence": "#222222"}


def make_figures(output, data, config, summary, retention, variants, dataset, case):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.grid": True, "grid.alpha": .18})
    directory = output/"figures"
    directory.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(directory/(name+".pdf"), bbox_inches="tight")
        fig.savefig(directory/(name+".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Data and split figure, including test only after the protocol is frozen.
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(data.times, data.raw[:, -1].numpy(), color="#333333", lw=.5)
    for split, color in (("train", "#56B4E9"), ("validation", "#E69F00"), ("test", "#009E73")):
        start, end = data.bounds(split)
        ax.axvspan(data.times[start], data.times[end-1], color=color, alpha=.15, label=split)
    ax.set(ylabel="Oil temperature (original OT units)", xlabel="Observation time",
           title="ETTh1 and the frozen chronological split")
    ax.legend(loc="upper right", ncol=3, frameon=False)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    save(fig, "data_and_splits")

    # Actual validation trajectories, with selected checkpoints marked.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for axis, prefix, title in zip(axes, ("Q", "G"), ("Quantile", "Gaussian members")):
        for folder in sorted((output/"fits").glob(prefix+"_s*")):
            with (folder/"history.csv").open() as handle:
                records = list(csv.DictReader(handle))
            status = json.loads((folder/"status.json").read_text())
            epochs = np.array([int(r["epoch"]) for r in records])
            scores = np.array([float(r["validation_interval_score"]) for r in records])
            line, = axis.plot(epochs, scores, lw=1, alpha=.8, label=f"seed {status['seed']}")
            axis.scatter(status["best_epoch"], status["best_validation_interval_score"],
                         s=17, color=line.get_color(), zorder=3)
        axis.set(title=title, xlabel="Epoch", ylabel="Validation interval score (lower is better)")
        axis.legend(frameon=False, fontsize=7, ncol=3)
    fig.tight_layout()
    save(fig, "validation_learning_curves")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8))
    for axis, metric, label in zip(axes.ravel(), ("mae", "coverage90", "width", "interval_score"),
                                   ("MAE", "90% interval coverage", "Mean interval width", "Interval score")):
        for method in (*METHODS, "seasonal_naive", "persistence"):
            if metric != "mae" and method not in METHODS:
                continue
            records = sorted((r for r in summary if r["method"] == method and r["regime"] == "all"),
                             key=lambda r: r["horizon"])
            h = np.array([r["horizon"] for r in records])
            mean = np.array([r[metric+"_mean"] for r in records])
            axis.plot(h, mean, color=COLORS[method], label=NAMES[method],
                      lw=1.4, linestyle="--" if method not in METHODS else "-")
            if method in METHODS:
                std = np.array([r[metric+"_seed_std"] or 0 for r in records])
                low, high = mean-std, mean+std
                if metric == "coverage90":
                    low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
                axis.fill_between(h, low, high, color=COLORS[method], alpha=.1)
        if metric == "coverage90":
            axis.axhline(.9, color="black", ls=":", lw=1)
            axis.set_ylim(0, 1.02)
        axis.set(xlabel="Forecast horizon (hours)", ylabel=label)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Frozen test evaluation; shading is training-repeat SD, not a confidence interval", fontsize=11)
    fig.tight_layout()
    save(fig, "metrics_by_horizon")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for axis, horizon in zip(axes, config["evaluation"]["report_horizons"]):
        for method in METHODS:
            records = [r for r in retention if r["method"] == method and r["horizon"] == horizon
                       and r["uncertainty_score"] == "width"]
            fractions = sorted(set(r["retained_fraction_requested"] for r in records))
            mean, std, random = [], [], []
            for fraction in fractions:
                subset = [r for r in records if r["retained_fraction_requested"] == fraction]
                values = [r["mae_retained"] for r in subset]
                mean.append(np.mean(values))
                std.append(np.std(values, ddof=1))
                random.append(np.mean([r["random_retention_mean"] for r in subset]))
            mean, std = np.array(mean), np.array(std)
            axis.plot(fractions, mean, "o-", color=COLORS[method], ms=3, label=NAMES[method])
            axis.fill_between(fractions, mean-std, mean+std, color=COLORS[method], alpha=.1)
            axis.plot(fractions, random, "--", color=COLORS[method], alpha=.6, lw=1)
        axis.set(title=f"h = {horizon} hours", xlabel="Fraction retained (narrowest intervals)", ylabel="Retained-forecast MAE")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Solid: width-ranked retention; dashed: random-retention mean; shading: seed SD", fontsize=11)
    fig.tight_layout()
    save(fig, "risk_retention")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for axis, h in zip(axes, config["evaluation"]["report_horizons"]):
        for regime, offset, color in (("ordinary", -.17, "#56B4E9"), ("high", .17, "#E69F00")):
            records = [next((r for r in summary if r["method"] == m and r["horizon"] == h
                             and r["regime"] == regime), None) for m in METHODS]
            if any(r is None for r in records):
                continue
            axis.bar(np.arange(4)+offset, [r["coverage90_mean"] for r in records], width=.32,
                     yerr=[r["coverage90_seed_std"] or 0 for r in records], color=color,
                     label=f"{regime} (N={records[0]['n_origins']})", capsize=2)
        axis.axhline(.9, color="black", ls=":", lw=1)
        axis.set(title=f"h = {h} hours", ylim=(0, 1.08), ylabel="90% interval coverage")
        axis.set_xticks(range(4), ["Quantile", "Single G", "M=2", "M=3"], rotation=20)
        axis.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Historical-volatility groups use the threshold fitted on training origins", fontsize=11)
    fig.tight_layout()
    save(fig, "coverage_by_volatility")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for h in config["evaluation"]["report_horizons"]:
        records = [next(r for r in summary if r["method"] == m and r["horizon"] == h
                        and r["regime"] == "all") for m in
                   ("gaussian_single", "gaussian_ensemble_m2", "gaussian_ensemble_m3")]
        ax.errorbar([1, 2, 3], [r["interval_score_mean"] for r in records],
                    yerr=[r["interval_score_seed_std"] or 0 for r in records],
                    marker="o", capsize=3, label=f"h={h}")
    ax.set(xlabel="Number of Gaussian members", ylabel="Interval score (lower is better)",
           title="Ensemble-size ablation; error bars are training-repeat SD", xticks=[1, 2, 3])
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "ensemble_ablation")

    index = case["origin_index"]
    times = [data.times[dataset.origins[index]+h] for h in range(1, 97)]
    truth = dataset.raw_targets()[index]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, sharey=True)
    example_rows = []
    for axis, method in zip(axes, ("quantile", "gaussian_single", "gaussian_ensemble_m3")):
        variant = next(v for v in variants if v["repeat"] == 0 and v["method"] == method)
        q = variant["quantiles"][index]
        axis.fill_between(times, q[:, 0], q[:, 2], color=COLORS[method], alpha=.2, label="90% marginal interval")
        axis.plot(times, q[:, 1], color=COLORS[method], label="Predictive median", lw=1.1)
        axis.plot(times, truth, color="black", label="Observed OT", lw=1)
        axis.axvline(times[23], color="#777777", ls=":", lw=1)
        axis.set(title=NAMES[method], ylabel="Original OT units")
        for h in range(96):
            example_rows.append({"method": method, "horizon": h+1,
                                 "target_time": times[h].isoformat(sep=" "), "y_true": float(truth[h]),
                                 "q05": float(q[h, 0]), "q50": float(q[h, 1]), "q95": float(q[h, 2])})
    axes[0].legend(frameon=False, fontsize=8, ncol=3)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    axes[-1].set_xlabel("Future target time for one common forecast origin")
    fig.suptitle(f"Illustrative case from {case['origin_time']}; outcome-selected, not representative", fontsize=10)
    fig.tight_layout()
    save(fig, "illustrative_forecast")
    from .artifacts import write_csv
    write_csv(output/"etth1_interval_miss_forecasts.csv", example_rows)
