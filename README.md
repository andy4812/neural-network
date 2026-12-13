# Knowing When Forecasts Are Unreliable

**ENM 5310 final project — Transformer forecasting, prediction intervals, and failure analysis**

## Research question and findings

At a fixed forecast horizon, **do wider prediction intervals identify forecasts with larger errors?** We compare direct quantile prediction with Gaussian deep ensembles, diagnose long-horizon bias, and test a parameter-free last-observation anchor on a second dataset.

![Measured results](figures/overview.png)

The original ETTh1 three-member ensemble achieves 96.7%, 71.5%, and 61.4% coverage at 1/24/96 hours for nominal 90% intervals. Retaining the narrowest 20% of its intervals reduces error at 1h but increases error at 24/96h relative to random retention. Bias repair improves ETTh1 accuracy, but its long-horizon MAE improvement does not consistently replicate on ETTh2.

The figure shows means, not confidence intervals. Panels A/B concern the original ETTh1 ensemble; C compares the anchor with the original single Gaussian; D shows all three paired ETTh2 seeds. Dashed lines in A/D denote nominal 90% coverage/persistence respectively. Source CSVs and the plot generator are included.

## Method and code guide

Input: 96 observed hours × 7 variables; output: the next 96 hourly oil temperatures (OT).
Six non-overlapping 16-hour patches are projected to width 64, followed by two pre-LN Transformer encoder blocks (4 attention heads, FFN 256, GELU, dropout 0.1), flattening, and a probabilistic head. Attention operates on historical tokens only. Standard attention blocks use PyTorch's implementation. Channels mix within patches; this is not a full channel-independent PatchTST reproduction. See the [architecture diagram](figures/architecture.pdf).

| Implementation | Purpose |
|---|---|
| [models.py](forecasting/models.py) | Patch Transformer; separately trained ordered quantile and Gaussian heads |
| [losses.py](forecasting/losses.py) | Quantile pinball loss and Gaussian negative log-likelihood |
| [distributions.py](forecasting/distributions.py) | Equal-weight Gaussian mixtures; float64 CDF inversion for quantiles |
| [anchor.py](forecasting/anchor.py) | Original, output-only anchor and relative-history anchor variants |
| [data.py](forecasting/data.py), [windows.py](forecasting/windows.py) | Train-only scaling, chronological windows, historical volatility and leakage checks |
| [evaluation.py](forecasting/evaluation.py), [metrics.py](forecasting/metrics.py) | Baselines, interval quality, retention and paired block bootstrap |
| [tests/](tests/) | Shape, objective, leakage, mixture, checkpoint and pipeline checks |

Quantiles q05/q50/q95 use softplus gaps to enforce ordering and minimize average pinball loss. The Gaussian head predicts mean and positive variance and minimizes `0.5*log(variance) + (y-mean)^2/(2*variance)`. Its omitted additive constant does not affect fitting. Parameter counts are 218,464 for quantiles and 181,504 for a single Gaussian.

An ensemble averages independent Gaussian predictive distributions. Its total variance is mean member variance plus variance of member means (denominator M); quantiles are obtained from the mixture CDF. Member disagreement is an epistemic-uncertainty proxy, not an exact Bayesian posterior.

The relative anchor subtracts the latest OT from historical OT only and restores it to the output mean; load channels keep their training-based normalization. It adds no parameters. The output-only variant isolates historical centering from output restoration.

## Experimental design and results

[ETTh1/ETTh2 data instructions](data/README.md): pinned snapshots, 17,420 hourly rows each; chronological 60/20/20 split; training-only mean/population-SD scaling. Complete 96h target windows remain within each split. Counts are 10,261 train and 3,389 validation/test windows per dataset.

Training uses AdamW (lr 0.001, batch 64, weight decay 0.0001, gradient clip 1), at most 40 epochs and patience 6. Checkpoints minimize validation mean 90% interval score across all 96 horizons. Reported metrics include MAE, coverage, width, pinball, interval score, retention and measured cost. Persistence and 24h seasonal naive are point baselines with no invented intervals.

| Stage | Controlled comparison |
|---|---|
| [Original ETTh1](config_experiment.json) | Quantile seeds 0/3/6; Gaussian groups [0,1,2], [3,4,5], [6,7,8]; ensemble M=1/2/3 ablation |
| [ETTh1 diagnostic](config_anchor.json) | Original/output-anchor/relative-anchor, paired seeds 0/3/6 and identical initial weights |
| [ETTh2 replication](config_etth2.json) | Original/relative-anchor/persistence, same settings and seeds, refitted on ETTh2 |

ETTh1 anchoring is **exploratory**, designed after viewing original test failures. ETTh2 uses the fixed design without further test-based tuning; it is not zero-shot weight transfer. The 27 recorded fits include three original-control replays and are not 27 independent repetitions. Each stochastic comparison has three repetitions.

Test MAE, original OT units, mean ± training-seed SD:

| Dataset | Horizon | Original Gaussian | Relative + anchor | Persistence |
|---|---:|---:|---:|---:|
| ETTh1 | 24h | 2.72 ± 0.17 | 1.97 ± 0.13 | 1.72 |
| ETTh1 | 96h | 3.65 ± 0.24 | 2.84 ± 0.14 | 2.90 |
| ETTh2 | 24h | 4.78 ± 0.23 | 4.42 ± 0.02 | 3.50 |
| ETTh2 | 96h | 6.83 ± 0.40 | 6.96 ± 0.57 | 6.17 |

At ETTh2 h=96, absolute signed bias improves in every seed, but MAE improves in only one. Bias correction does not guarantee improved accuracy. The original ETTh1 ensemble improves 96h interval score from 32.72 to 29.30 versus single Gaussian, while MAE changes from 3.65 to 3.68; it still undercovers.

Key evidence: [original results](results/project_v1/main_results.csv), [all original run metrics](results/project_v1/metrics_by_run.csv), [retention](results/project_v1/risk_retention.csv), [cost](results/project_v1/model_cost.csv), [anchor ablation](results/anchor_v1/comparison_h1_h24_h96.csv), [cross-dataset results](results/etth2_v1/cross_dataset_comparison.csv), [paired seeds](results/etth2_v1/paired_seed_results.csv), and [stability counts](results/etth2_v1/stability_by_dataset.csv). Bootstrap sensitivity tables are retained for each stage. [Provenance](results/PROVENANCE.json) records copied-file hashes and portable protocol snapshots. CSVs are byte-identical exports of the completed experiments.

## Reproduce

Recorded environment: Python 3.12.14 / PyTorch 2.15.0 / macOS arm64 CPU / two threads. Other hardware may change numerical results and timing. Run from this repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/make_figures.py
```

The real ETTh2 snapshot test is skipped when its raw CSV is absent. Other tests use small fixtures. Plot regeneration uses the included CSVs and requires no raw data or weights.

Optional one-batch training/export check, then full experiments in dependency order:

```bash
.venv/bin/python run_smoke.py --download --output-dir runs/smoke
.venv/bin/python run_experiment.py --download --output-dir runs/project_v1
.venv/bin/python run_anchor_experiment.py --output-dir runs/anchor_v1
.venv/bin/python run_etth2_experiment.py --download --output-dir runs/etth2_v1
```

Downloads require curl. Output directories must be new, or use `--resume` with matching frozen settings. Later experiments reference earlier protocols/checkpoints. Raw data and complete weights, logs and forecast arrays are excluded from this small submission; rerunning generates them under `data/` and `runs/`. Included `results/` are recorded evidence and are not automatically replaced by rerunning. The final written report is not included in this code package.

## Limitations and references

Intervals are marginal future-observation intervals, not simultaneous trajectory bands. High coverage alone can come from excessive width. Overlapping windows are dependent; seed SD is not a sampling confidence interval, and block-bootstrap intervals condition on the observed fits. Ensembles can share bias. Anchor risk-retention curves were not evaluated. Two related datasets do not establish general superiority or conditional calibration; possible failure mechanisms are hypotheses rather than established causes.

Related work: [PatchTST (Nie et al., ICLR 2023)](https://arxiv.org/abs/2211.14730), [Deep Ensembles (Lakshminarayanan et al., NeurIPS 2017)](https://arxiv.org/abs/1612.01474), [NLinear motivation (Zeng et al., AAAI 2023)](https://arxiv.org/abs/2205.13504), and [Informer / ETT (Zhou et al., AAAI 2021)](https://arxiv.org/abs/2012.07436). Standard patching and last-value subtraction/restoration are attributed to prior work; our contribution is the controlled empirical comparison, diagnosis and replication.
