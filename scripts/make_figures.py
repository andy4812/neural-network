"""Regenerate GitHub/paper figures using ONLY the small published result tables."""

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COLORS = {"quantile": "#0072B2", "gaussian_single": "#D55E00", "gaussian_ensemble_m3": "#A64F89",
          "absolute": "#D55E00", "output_anchor": "#0072B2", "relative_anchor": "#009E73",
          "persistence": "#333333", "seasonal_naive": "#7F7F7F"}
NAMES = {"quantile": "Quantile", "gaussian_single": "Gaussian single", "gaussian_ensemble_m3": "Ensemble M=3",
         "absolute": "Original Gaussian", "output_anchor": "Output anchor only", "relative_anchor": "Relative history + anchor",
         "persistence": "Persistence", "seasonal_naive": "Seasonal naive"}
CORE = ("quantile", "gaussian_single", "gaussian_ensemble_m3")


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


def number(row, key):
    return float(row[key]) if row.get(key) not in (None, "") else 0.


def main():
    main_rows = read_csv(ROOT/"results/project_v1/main_results.csv")
    risk = read_csv(ROOT/"results/project_v1/risk_retention.csv")
    cross = read_csv(ROOT/"results/etth2_v1/cross_dataset_comparison.csv")
    pairs = read_csv(ROOT/"results/etth2_v1/paired_seed_results.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.titlesize": 11, "axes.labelsize": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .17, "grid.linewidth": .6,
                         "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white"})
    # GitHub overview: all values are pulled from the same CSVs used above.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axis = axes[0, 0]
    coverage = [number(one(main_rows, method="gaussian_ensemble_m3", horizon=h, regime="all"), "coverage90_mean")*100
                for h in (1, 24, 96)]
    axis.plot([0, 1, 2], coverage, "o-", color=COLORS["gaussian_ensemble_m3"], lw=2)
    axis.axhline(90, color="black", ls="--", lw=1)
    for x, y in enumerate(coverage): axis.annotate(f"{y:.1f}%", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
    axis.set(title="A  Long-horizon intervals miss the target", ylabel="ETTh1 ensemble coverage (%)", ylim=(0, 104))
    axis.set_xticks([0, 1, 2], ["1 hour", "24 hours", "96 hours"])
    axis = axes[0, 1]
    retained, random = [], []
    for h in (1, 24, 96):
        rows = [r for r in selected(risk, method="gaussian_ensemble_m3", horizon=h, uncertainty_score="width")
                if float(r["retained_fraction_requested"]) == .2]
        retained.append(np.mean([float(r["mae_retained"]) for r in rows]))
        random.append(np.mean([float(r["random_retention_mean"]) for r in rows]))
    x = np.arange(3)
    axis.bar(x-.18, retained, width=.34, label="Narrowest 20%", color=COLORS["gaussian_ensemble_m3"])
    axis.bar(x+.18, random, width=.34, label="Random 20%", color="#BBBBBB")
    axis.set(title="B  Narrow does not always mean accurate", ylabel="ETTh1 ensemble retained MAE")
    axis.set_xticks(x, ["1 hour", "24 hours", "96 hours"]); axis.legend(fontsize=8)
    axis = axes[1, 0]
    for index, h in enumerate((24, 96)):
        changes = []
        for dataset in ("ETTh1", "ETTh2"):
            old = number(one(cross, dataset=dataset, method="absolute", split="test", horizon=h), "mae_mean")
            new = number(one(cross, dataset=dataset, method="relative_anchor", split="test", horizon=h), "mae_mean")
            changes.append(100*(new/old-1))
        bars = axis.bar(np.arange(2)+(index-.5)*.32, changes, width=.3, label=f"h={h}", color=("#0072B2", "#009E73")[index])
        for bar, value in zip(bars, changes): axis.annotate(f"{value:+.1f}%", (bar.get_x()+bar.get_width()/2, value), xytext=(0, -12 if value < 0 else 5), textcoords="offset points", ha="center", fontsize=9)
    axis.axhline(0, color="black", lw=.8)
    axis.set(title="C  Bias repair has dataset-dependent gains", ylabel="Anchor MAE change vs original (%)", ylim=(-38, 10))
    axis.set_xticks([0, 1], ["ETTh1", "ETTh2"]); axis.legend(fontsize=8, loc="lower right")
    axis = axes[1, 1]
    for x, seed in enumerate((0, 3, 6)):
        r = one(pairs, dataset="ETTh2", split="test", horizon=96, seed=seed)
        old, new = float(r["original_mae"]), float(r["relative_mae"])
        axis.plot([x-.1, x+.1], [old, new], color="#AAAAAA", lw=1)
        axis.scatter(x-.1, old, color=COLORS["absolute"], s=35, label="Original" if x == 0 else None)
        axis.scatter(x+.1, new, color=COLORS["relative_anchor"], s=35, label="Anchor" if x == 0 else None)
    persistence = float(one(cross, dataset="ETTh2", split="test", method="persistence", horizon=96)["mae_mean"])
    axis.axhline(persistence, color="#444444", ls="--", lw=1, label="Persistence")
    axis.set(title="D  ETTh2 at 96h: only 1/3 seeds improves", ylabel="ETTh2 96-hour MAE")
    axis.set_xticks([0, 1, 2], ["Seed 0", "Seed 3", "Seed 6"]); axis.legend(fontsize=8, loc="upper right")
    fig.suptitle("Forecast uncertainty with small Transformers", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2.2, w_pad=2.)
    output = ROOT/"figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output/"overview.png", dpi=240, bbox_inches="tight")
    fig.savefig(output/"overview.pdf", bbox_inches="tight", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print("Generated figures/overview.png and overview.pdf from the included CSVs")


if __name__ == "__main__":
    main()
