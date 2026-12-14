"""Regenerate the presentation figures from the completed local runs."""

import csv
import hashlib
import json
import os
import sys
import math
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "etth-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"quantile": "#0072B2", "gaussian_single": "#D55E00", "gaussian_ensemble_m3": "#A64F89",
          "absolute": "#D55E00", "output_anchor": "#0072B2", "relative_anchor": "#009E73",
          "persistence": "#333333", "seasonal_naive": "#7F7F7F"}
NAMES = {"quantile": "Quantile", "gaussian_single": "Gaussian single", "gaussian_ensemble_m3": "Ensemble M=3",
         "absolute": "Original Gaussian", "output_anchor": "Output anchor only", "relative_anchor": "Relative history + anchor",
         "persistence": "Persistence", "seasonal_naive": "Seasonal naive"}
CORE = ("quantile", "gaussian_single", "gaussian_ensemble_m3")


RUNS = ROOT / "runs"
STAGES = ("project_v1", "anchor_v1", "etth2_v1")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def selected(rows, **filters):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in filters.items())]


def one(rows, **filters):
    result = selected(rows, **filters)
    if len(result) != 1:
        raise ValueError(f"Expected one row for {filters}, got {len(result)}")
    return result[0]


def apply_figure_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.titlesize": 11, "axes.labelsize": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .17, "grid.linewidth": .6,
                         "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white"})


def plot_etth1_retention(risk, main_rows, output):
    """Compare width-ranked and random retention at each fixed forecast horizon."""
    apply_figure_style()
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey="col")
    x = [20, 40, 60, 80, 100]
    for i, model in enumerate(CORE):
        for j, h in enumerate((1, 24, 96)):
            ax = axes[i, j]
            rows = selected(risk, method=model, horizon=h, uncertainty_score="width")
            narrow, random = [], []
            for pct in x:
                group = [r for r in rows if float(r["retained_fraction_requested"]) == pct/100]
                if sorted(r["repeat"] for r in group) != ["0", "1", "2"]:
                    raise ValueError(f"Expected three runs for {model}, {h}h, {pct}% retained")
                narrow.append(np.mean([float(r["mae_retained"]) for r in group]))
                random.append(np.mean([float(r["random_retention_mean"]) for r in group]))
            full = float(one(main_rows, method=model, horizon=h, regime="all")["mae_mean"])
            np.testing.assert_allclose([narrow[-1], random[-1]], full, atol=1e-5)
            ax.plot(x, narrow, "o-", color=COLORS[model], lw=2, ms=5, label="Narrowest first")
            ax.plot(x, random, "--", color="#444444", lw=1, label="Random retention")
            panel = chr(ord("A") + 3*i + j)
            ax.set_title(f"{panel}  {NAMES[model]}, {h}h")
            ax.set_xticks(x)
            ax.margins(y=.15)
            if j == 0:
                ax.set_ylabel("Retained MAE (OT units)")
            if i == 2:
                ax.set_xlabel("Forecasts retained (%)")
    fig.suptitle("ETTh1 error after selecting forecasts by interval width", fontsize=15, fontweight="bold")
    handles = [axes[i, 0].lines[0] for i in range(3)] + [axes[0, 0].lines[1]]
    fig.legend(handles, [NAMES[m] for m in CORE] + ["Random retention"],
               loc="upper center", bbox_to_anchor=(.5, .946), ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .94), h_pad=1.7, w_pad=2.)
    output.mkdir(exist_ok=True)
    fig.savefig(output/"etth1_risk_retention.png", dpi=240, bbox_inches="tight")
    fig.savefig(output/"etth1_risk_retention.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def check_validation(output):
    """Rescore every restored validation forecast and plot the anchor learning curves."""
    histories = {}
    for stage in STAGES:
        folder = RUNS / stage
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        settings = (protocol.get("config") or protocol["base_config"])["training"]
        dataset = "ETTh2" if stage == "etth2_v1" else "ETTh1"
        raw = ROOT / "data" / f"{dataset}.csv"
        if digest(raw) != protocol["data_sha256"]:
            raise ValueError(f"Unexpected data in {raw}")
        with raw.open(encoding="utf-8-sig", newline="") as f:
            ot = np.array([float(row["OT"]) for row in csv.DictReader(f)], dtype=np.float32)
        origins = np.arange(int(.6*len(ot))-1, int(.8*len(ot))-96)
        truth = ot[origins[:, None]+np.arange(1, 97)]
        if stage == "project_v1":
            names = [r["run_id"] for r in protocol["planned_runs"]]
        else:
            exp = protocol["experiment"]
            names = [f"{v}_s{seed}" for v in exp["variants"] for seed in exp["seeds"]]
        for name in names:
            fit = folder / "fits" / name
            status = json.loads((fit / "status.json").read_text())
            with (fit / "history.csv").open(newline="") as f:
                scores = [float(r["validation_interval_score"]) for r in csv.DictReader(f)]
            best, epoch = math.inf, 0
            for i, score in enumerate(scores, 1):
                if not math.isfinite(score) or i-epoch > settings["patience"]:
                    raise ValueError(f"Invalid validation history in {fit}")
                if score < best - settings["min_improvement"]:
                    best, epoch = score, i
            if (status["status"] != "complete" or not status["checkpoint_round_trip_passed"]
                    or epoch != status["best_epoch"] or len(scores) != status["epochs_run"]
                    or len(scores) != min(epoch+settings["patience"], settings["max_epochs"])):
                raise ValueError(f"Unexpected checkpoint or stopping epoch in {fit}")
            with np.load(fit / "validation_predictions.npz", allow_pickle=False) as pred:
                np.testing.assert_array_equal(pred["origin_id"], origins)
                lo, mid, hi = np.moveaxis(pred["quantiles"].astype(float), -1, 0)
            if not np.all((lo <= mid) & (mid <= hi)):
                raise ValueError(f"Invalid quantiles in {fit}")
            # Independent calculation in original OT units across every hour and origin.
            restored = (hi-lo + 20*np.maximum(lo-truth, 0) + 20*np.maximum(truth-hi, 0)).mean()
            np.testing.assert_allclose([restored, status["best_validation_interval_score"]],
                                       best, rtol=1e-6, atol=1e-5)
            histories[stage, name] = scores, epoch
    print(f"Verified validation scores, selected epochs and stopping rules for {len(histories)} fits.")
    apply_figure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    panels = [("anchor_v1", "absolute", "A  ETTh1 original Gaussian"),
              ("anchor_v1", "output_anchor", "B  ETTh1 output anchor"),
              ("anchor_v1", "relative_anchor", "C  ETTh1 relative anchor"),
              ("etth2_v1", "relative_anchor", "D  ETTh2 relative anchor")]
    for ax, (stage, method, title) in zip(axes.flat, panels):
        for seed, color in zip((0, 3, 6), ("#0072B2", "#D55E00", "#009E73")):
            values, epoch = histories[stage, f"{method}_s{seed}"]
            ax.plot(range(1, len(values)+1), values, "o-", ms=3, lw=1.5,
                    label=f"Seed {seed}", color=color)
            ax.scatter(epoch, values[epoch-1], s=85, edgecolors=color,
                       linewidths=1.6, facecolors="none", clip_on=False)
        ax.set(title=title, xlabel="Epoch", ylabel="Validation interval score")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=9))
        ax.margins(x=.055, y=.13)
    fig.suptitle("Anchor validation scores by epoch", fontsize=15, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", markerfacecolor="none", color="black", ls=""))
    fig.legend(handles, labels+["Selected epoch"], loc="upper center",
               bbox_to_anchor=(.5, .94), ncol=4)
    fig.tight_layout(rect=(0, 0, 1, .92), h_pad=1.8, w_pad=2)
    fig.savefig(output / "anchor_validation_curves.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def case_series(case, forecasts):
    """Reject an unaligned example before using it in the presentation."""
    method = "gaussian_ensemble_m3"
    rows = selected(forecasts, method=method)
    x, y, lo, mid, hi = [np.array([float(r[k]) for r in rows])
                         for k in ("horizon", "y_true", "q05", "q50", "q95")]
    h = case["horizon"]
    np.testing.assert_array_equal(x, np.arange(1, 97))
    origin = datetime.fromisoformat(case["origin_time"])
    for lead, row in enumerate(rows, 1):
        if datetime.fromisoformat(row["target_time"]) != origin + timedelta(hours=lead):
            raise ValueError("Case forecast timestamps do not match the issue time")
    if not (np.isfinite([y, lo, mid, hi]).all() and (lo <= mid).all() and (mid <= hi).all()):
        raise ValueError("Invalid interval trajectory")
    if h != 24 or lo[h-1] <= y[h-1] <= hi[h-1]:
        raise ValueError("The selected forecast is not a 24-hour interval miss")
    summary = one(case["methods_same_origin_repeat0"], method=method)
    np.testing.assert_array_equal([y[h-1], lo[h-1], mid[h-1], hi[h-1]],
                                  [case["y_true"], summary["q05"], summary["q50"], summary["q95"]])
    return x, y, lo, mid, hi


def plot_case(output, project):
    case = json.loads((project/"etth1_interval_miss_summary.json").read_text())
    x, y, lo, mid, hi = case_series(case, read_csv(project/"etth1_interval_miss_forecasts.csv"))
    h = case["horizon"]
    color = COLORS["gaussian_ensemble_m3"]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.fill_between(x, lo, hi, color=color, alpha=.17, label="90% interval")
    ax.plot(x, mid, color=color, lw=1.6, label="Ensemble median")
    ax.plot(x, y, color="#222222", lw=1.35, label="Observed OT")
    ax.axvline(h, color="#777777", ls="--", lw=.9)
    ax.scatter(h, y[h-1], color="#D55E00", zorder=4)
    ax.annotate(f"{h}h observation {y[h-1]:.2f}     Interval [{lo[h-1]:.2f}, {hi[h-1]:.2f}]",
                (h, y[h-1]), xytext=(.43, .07), textcoords="axes fraction", fontsize=9,
                bbox=dict(facecolor="white", alpha=.94, edgecolor="none"),
                arrowprops=dict(arrowstyle="->", color="#D55E00"))
    ax.set(xlabel="Hours ahead", ylabel="Oil temperature (OT units)", xlim=(1, 96),
           xticks=[1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.margins(y=.22)
    fig.suptitle(f"ETTh1 ensemble forecast issued {case['origin_time'][:16]}", weight="bold", fontsize=14)
    fig.legend(loc="upper center", bbox_to_anchor=(.5, .915), ncol=3)
    fig.text(.5, .025, f"Three-member ensemble, run 0   ·   First 24h miss in the {case['regime']}-volatility group"
             f"   ·   {case['subgroup_misses']} of {case['subgroup_origins']} intervals missed",
             ha="center", fontsize=9, color="#475667")
    fig.tight_layout(rect=(0, .06, 1, .89))
    fig.savefig(output/"etth1_interval_miss.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_overview(main_rows, risk, cross, pairs, output):
    """Summarize the local test runs. The two dashed lines have different meanings."""
    horizons = (1, 24, 96)
    ensemble = "gaussian_ensemble_m3"
    summaries = [one(main_rows, method=ensemble, horizon=h, regime="all") for h in horizons]
    coverage = [100 * float(row["coverage90_mean"]) for row in summaries]
    retained, random = [], []
    for h in horizons:
        rows = [r for r in selected(risk, method=ensemble, horizon=h, uncertainty_score="width")
                if float(r["retained_fraction_requested"]) == .2]
        if sorted(r["repeat"] for r in rows) != ["0", "1", "2"]:
            raise ValueError(f"Expected three distinct ensemble runs at {h}h")
        retained.append(np.mean([float(r["mae_retained"]) for r in rows]))
        random.append(np.mean([float(r["random_retention_mean"]) for r in rows]))

    def test_mae(dataset, method, h):
        return float(one(cross, dataset=dataset, method=method, split="test", horizon=h)["mae_mean"])

    seeds = (0, 3, 6)
    paired = [one(pairs, dataset="ETTh2", split="test", horizon=96, seed=s) for s in seeds]
    original = [float(r["original_mae"]) for r in paired]
    anchored = [float(r["relative_mae"]) for r in paired]
    persistence = test_mae("ETTh2", "persistence", 96)
    np.testing.assert_allclose([np.mean(original), np.mean(anchored)],
                               [test_mae("ETTh2", m, 96) for m in ("absolute", "relative_anchor")])
    np.testing.assert_allclose([float(r["persistence_mae"]) for r in paired], persistence)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.1))
    fig.subplots_adjust(left=.077, right=.975, top=.785, bottom=.155, hspace=.78, wspace=.235)
    ink, muted = "#1c2733", "#475667"
    fig.suptitle("Oil temperature forecasts on ETTh1 and ETTh2", y=.982, fontsize=17,
                 color=ink, fontweight="bold")
    fig.text(.5, .917, "Test results    ·    MAE = mean absolute error in oil temperature units    ·    Lower MAE is better",
             color=muted, fontsize=10.5, ha="center")

    def heading(ax, title, detail):
        ax.text(0, 1.19, title, transform=ax.transAxes, fontsize=11.7, color=ink, weight="bold")
        ax.text(0, 1.065, detail, transform=ax.transAxes, fontsize=9.4, color=muted)
        ax.set_axisbelow(True)
        ax.grid(False, axis="x")
        ax.spines[["left", "bottom"]].set_color("#9aa5b1")
        ax.tick_params(colors=ink, length=3)

    def reference(ax, value, text, position, offset):
        ax.axhline(value, color=muted, ls=(0, (5, 3)), lw=1.35, zorder=1.8)
        ax.annotate(text, (position, value), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, offset), textcoords="offset points", ha="right",
                    va="bottom" if offset > 0 else "top", color=muted, fontsize=9.5, weight="bold")

    x = np.arange(3)
    labels = ["1 hour", "24 hours", "96 hours"]
    ax = axes[0, 0]
    heading(ax, "A   Coverage of 90% prediction intervals",
            "ETTh1  ·  Observations inside the three-member ensemble interval")
    ax.set(ylim=(48, 108), xlim=(-.2, 2.2), ylabel="Observed coverage")
    ax.set_yticks(range(50, 101, 10), [f"{t}%" for t in range(50, 101, 10)])
    ax.set_xticks(x, labels)
    reference(ax, 90, "90% target coverage", .985, 4)
    ax.plot(x, coverage, "o-", color=COLORS[ensemble], ms=6, lw=2.3)
    for i, v in enumerate(coverage):
        ax.annotate(f"{v:.1f}%", (i, v), xytext=(0, 8), textcoords="offset points",
                    ha="center", color=COLORS[ensemble], weight="bold", fontsize=10)

    ax = axes[0, 1]
    heading(ax, "B   Does choosing narrower intervals reduce error?",
            "ETTh1  ·  Three-member ensemble, 20% of forecasts kept per horizon")
    for shift, values, name, color in [(-.18, retained, "Narrowest 20%", COLORS[ensemble]),
                                       (.18, random, "Random 20%", "#b5bfc9")]:
        bars = ax.bar(x+shift, values, width=.33, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9.5, color=ink)
    ax.set(ylim=(0, max(retained+random)*1.2), ylabel="MAE of selected forecasts")
    ax.set_xticks(x, labels)
    ax.legend(loc="upper left", fontsize=9.2)

    ax = axes[1, 0]
    heading(ax, "C   How much does anchoring change error?",
            "Relative anchor vs. single Gaussian  ·  Negative values mean lower MAE")
    datasets = ("ETTh1", "ETTh2")
    for index, h in enumerate((24, 96)):
        changes = [100*(test_mae(d, "relative_anchor", h)/test_mae(d, "absolute", h)-1)
                   for d in datasets]
        bars = ax.bar(np.arange(2)+(index-.5)*.34, changes, width=.31,
                      label=f"{h} hours ahead", color=("#0072B2", "#56B4E9")[index])
        ax.bar_label(bars, fmt="%+.1f%%", padding=3, fontsize=9.5, color=ink)
    ax.axhline(0, color=muted, lw=1)
    ax.set_ylabel("Change in MAE (%)")
    ax.margins(y=.22)
    ax.set_xticks([0, 1], datasets)
    ax.legend(fontsize=9.2, loc="lower right")

    ax = axes[1, 1]
    wins = sum(a < b for a, b in zip(anchored, original))
    heading(ax, "D   Does anchoring help across training seeds?",
            f"ETTh2 at 96 hours  ·  Anchoring lowered MAE in {wins} of {len(seeds)} paired runs")
    for i, (base, anchor) in enumerate(zip(original, anchored)):
        ax.plot([i-.135, i+.135], [base, anchor], color="#99a5b1", lw=1.6)
        for shift, v, method, label in [(-.135, base, "absolute", "Single Gaussian"),
                                        (.135, anchor, "relative_anchor", "Relative anchor")]:
            ax.scatter(i+shift, v, color=COLORS[method], s=40, zorder=3, label=label if i==0 else None)
            ax.annotate(f"{v:.2f}", (i+shift, v), xytext=(-7 if shift<0 else 7, 0),
                        textcoords="offset points", ha="right" if shift<0 else "left",
                        va="center", color=ink, fontsize=9)
    ax.set(xlim=(-.48, 2.48), ylim=(persistence-.30, max(original+anchored)+.27), ylabel="96-hour MAE")
    ax.set_xticks(x, [f"Seed {s}" for s in seeds])
    reference(ax, persistence, f"Persistence (last observed temperature) = {persistence:.2f} MAE", .985, -5)
    ax.legend(fontsize=9.2, loc="upper right", handletextpad=.3)

    fig.text(.077, .068, "Panels A–C average three runs. Panel B compares the narrowest intervals with 200 random samples of the same size per run.",
             fontsize=9.5, color=muted)
    fig.text(.077, .037, "In C and D, the relative anchor predicts changes from the last observed oil temperature. Each pair in D uses the same seed.",
             fontsize=9.5, color=muted)
    output.mkdir(exist_ok=True)
    fig.savefig(output/"overview.png", dpi=240, bbox_inches="tight", pad_inches=.18)
    fig.savefig(output/"overview.pdf", bbox_inches="tight", pad_inches=.18,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def build(runs, output):
    main_rows = read_csv(runs/"project_v1/main_results.csv")
    risk = read_csv(runs/"project_v1/risk_retention.csv")
    cross = read_csv(runs/"etth2_v1/cross_dataset_comparison.csv")
    pairs = read_csv(runs/"etth2_v1/paired_seed_results.csv")
    apply_figure_style()
    output.mkdir(parents=True, exist_ok=True)
    check_validation(output)
    plot_overview(main_rows, risk, cross, pairs, output)
    plot_etth1_retention(risk, main_rows, output)
    plot_case(output, runs/"project_v1")


def main():
    from scripts.publication import publish
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".eval-") as folder:
        output = Path(folder)
        build(RUNS, output)
        publish([(path, ROOT/"figures"/path.name) for path in output.iterdir()])
    print("Regenerated the overview, retention, case study and validation figures.")


if __name__ == "__main__":
    main()
