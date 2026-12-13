# Knowing When Forecasts Are Unreliable

**Predictive uncertainty with small Transformers on ETTh1 and ETTh2**  
ENM 5310 final project · PyTorch · Quantile regression · Deep ensembles

A point forecast does not tell a user when to trust it. This project studies an answerable question: **at a fixed forecast horizon, do wider prediction intervals identify forecasts with larger errors?** We use a small patch-based Transformer to compare direct quantile prediction and Gaussian deep ensembles, then investigate a simple last-observation anchor after observing long-horizon bias.

**Main result:** uncertainty quality depends on the horizon. Ensembles improve some interval scores, but narrow intervals can still select large long-horizon errors. Anchoring reduces bias, while its long-horizon MAE improvement fails to reproduce consistently on ETTh2.

![Overview of measured results](figures/github/overview.png)

## Guide for evaluation

The modeling and three experiment stages are complete. The final written report is being prepared separately; the included proposal and Overleaf asset example are not the final report. Results can be inspected without downloading data or training models.

| Evaluation criterion | Implementation and evidence |
|---|---|
| Clear research question | Fixed-horizon width-based risk screening; [retention results](results/project_v1/risk_retention.csv) and [plot](figures/paper/03_risk_retention.pdf) |
| Understanding the method | [Transformer and heads](forecasting/models.py), [objectives](forecasting/losses.py), [mixture distribution](forecasting/distributions.py), [architecture diagram](figures/paper/01_architecture.pdf) |
| Sensible baselines | Persistence and 24-hour seasonal naive, using observed history only; [evaluation](forecasting/evaluation.py) and [main results](results/project_v1/main_results.csv) |
| Ablation | Gaussian ensemble size M=1/2/3; [quality and cost plot](figures/paper/04_ensemble_ablation.pdf). Original/output-anchor/relative-anchor comparison; [results](results/anchor_v1/comparison_h1_h24_h96.csv) |
| Multiple seeds | Three repetitions per stochastic method; [fixed configuration](config_experiment.json), [per-run metrics](results/project_v1/metrics_by_run.csv), [paired replication seeds](results/etth2_v1/paired_seed_results.csv) |
| Quantitative evaluation | MAE, 90% coverage, width, pinball loss, interval score, retention and measured cost; [all result tables](results/README.md) |
| Honest failure analysis | Undercoverage, failed risk ranking, disclosed exploratory repair and ETTh2 counterexample; [paired-seed plot](figures/paper/07_paired_seed_replication.pdf) |
| Reproducibility | Pinned data, frozen protocols, tests and saved-artifact audits; [validation record](docs/RELEASE_VALIDATION.md) |

## Method

We forecast the next **96 hourly oil temperatures (OT)** from the preceding **96 hours of seven variables**. Models are trained from scratch. The application is a testbed for understanding Transformer forecasts and their uncertainty.

### Patch-based Transformer

```text
Observed history [B, 96, 7]
  -> six non-overlapping 16-hour patches [B, 6, 112]
  -> linear embedding + learned position [B, 6, 64]
  -> two pre-LN encoder blocks: 4 heads, FFN 256, GELU, dropout 0.1
  -> flatten [B, 384]
  -> quantile head OR Gaussian head, predicting all 96 horizons directly
```

Patches shorten the attention sequence; learned positions preserve temporal order. Self-attention connects historical patches, and pre-LN residual blocks support optimization. All encoder tokens are observed history, so bidirectional historical attention does not require a causal mask. Future targets never enter the encoder.

The implementation uses PyTorch's `TransformerEncoderLayer`; patching, probabilistic heads, objectives, mixture aggregation and evaluation are implemented in this repository. Channels are mixed within each patch, so this is not a complete channel-independent PatchTST reproduction. The models share an architecture and have **separately trained weights**.

### Probabilistic outputs

| Method | Output and training objective | Parameters |
|---|---|---:|
| Direct quantiles | q05/q50/q95; q50 plus positive softplus gaps enforces ordering; average pinball loss | 218,464 |
| Single Gaussian | Mean and `softplus(raw_variance) + 1e-6`; Gaussian negative log-likelihood | 181,504 |
| Deep ensemble | Independently fitted Gaussian members; equal-weight mixture, with quantiles obtained by float64 mixture-CDF bisection | M × 181,504 |

For residual `r = y - q`, pinball loss is `max(tau*r, (tau-1)*r)`. Gaussian NLL is `0.5*log(variance) + (y-mean)^2/(2*variance)`, averaged over examples and horizons; its additive constant is omitted.

Ensemble variance is **mean member variance + variance of member means**, using denominator M. Mixture quantiles come from the mixture CDF. Each horizon has a marginal predictive distribution; the model does not learn a joint 96-hour covariance. Ensemble disagreement is a proxy for epistemic uncertainty, not an exact Bayesian posterior variance.

### Diagnostic anchor

The relative-history variant subtracts the last observed OT from the **historical OT channel only**, predicts a change, and adds the same last OT back to the output mean. The six load channels retain their training-based normalization. This changes the representation without adding trainable parameters. An output-only anchor is included to separate output restoration from historical centering. See [implementation](forecasting/anchor.py).

## Data and experimental protocol

ETTh1 and ETTh2 each contain 17,420 hourly observations and seven numeric variables. Data are downloaded from a pinned [ETDataset](https://github.com/zhouhaoyi/ETDataset) commit and checked by SHA256; [data instructions](data/README.md) give the identities and download commands.

| Choice | Fixed setting |
|---|---|
| Split | Chronological 60% train / 20% validation / 20% test |
| Scaling | Each dataset's training mean and population SD only |
| Windows | History 96, forecast 96, stride 1; complete target stays in its split |
| Window counts | 10,261 train; 3,389 validation; 3,389 test per dataset |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001, batch 64, gradient clip 1 |
| Stopping | At most 40 epochs, patience 6 |
| Checkpoint | Lowest validation mean 90% interval score across all 96 horizons |
| Evaluation | All 96 horizons; highlighted h=1/24/96; ordinary/high historical volatility groups |
| Dependence sensitivity | Paired block bootstrap, block lengths 96 and 168 hours, 500 repetitions |

Historical context may precede a split boundary; the entire future target must remain in that split. These are custom splits, so the numbers are not directly comparable to standard ETT leaderboard scores. Point baselines have no invented prediction intervals.

### Three stages and their interpretation

| Stage | Design | Recorded fits |
|---|---|---:|
| [Original ETTh1 study](config_experiment.json) | Quantile seeds 0/3/6; Gaussian groups [0,1,2], [3,4,5], [6,7,8]; compare M=1/2/3 | 12 |
| [ETTh1 anchor ablation](config_anchor.json) | Original/output-anchor/relative-anchor; paired seeds 0/3/6 and identical initial weights | 9 |
| [ETTh2 replication](config_etth2.json) | Fixed original/relative-anchor comparison; same settings and seeds, refitted on ETTh2 | 6 |

The anchor experiment is **exploratory**, designed after inspecting original ETTh1 test failures. ETTh2 is a fixed-design second-dataset replication, with no further tuning on its test results. It is not zero-shot transfer of ETTh1 weights. Each checkpoint is selected on validation.

The anchor stage includes three exact replays of the original Gaussian controls. The 27 recorded fits are **not 27 independent repetitions**. Original M=1 uses seeds 0/3/6; M=2/3 use the first M members of each predeclared group. Persistence is deterministic.

## Results

### Interval quality and risk screening

For the original ETTh1 three-member ensemble, nominal 90% intervals achieve **96.7%, 71.5%, and 61.4% coverage** at 1/24/96 hours. At 96h, ensembling improves mean interval score from **32.72 to 29.30** relative to the single Gaussian, but mean MAE changes from **3.65 to 3.68**. It does not recover nominal long-horizon coverage.

To test whether uncertainty helps users decide which forecasts to retain, we rank origins by interval width **within each horizon**. Lower retained MAE is better:

| Horizon | MAE: narrowest 20% retained | MAE: random 20% retained |
|---|---:|---:|
| 1h | 0.703 | 0.893 |
| 24h | 3.906 | 2.711 |
| 96h | 4.727 | 3.679 |

Values average three ensemble repetitions; random references average 200 subsets per repetition. Narrow intervals select lower errors at 1h, but larger errors at 24/96h. **Good interval scores and useful error ranking are separate properties.** See [interval-quality plot](figures/paper/02_original_interval_quality.pdf), [retention plot](figures/paper/03_risk_retention.pdf), and [source tables](results/README.md).

### Does bias repair generalize?

Test MAE in each dataset's original OT units; stochastic entries are mean ± training-seed SD over seeds 0/3/6:

| Dataset | Horizon | Original Gaussian | Relative history + anchor | Persistence |
|---|---:|---:|---:|---:|
| ETTh1 | 24h | 2.72 ± 0.17 | 1.97 ± 0.13 | 1.72 |
| ETTh1 | 96h | 3.65 ± 0.24 | 2.84 ± 0.14 | 2.90 |
| ETTh2 | 24h | 4.78 ± 0.23 | 4.42 ± 0.02 | 3.50 |
| ETTh2 | 96h | 6.83 ± 0.40 | 6.96 ± 0.57 | 6.17 |

At ETTh2 h=96, anchoring reduces the absolute signed bias of **all three seeds**, but improves MAE in **only one seed**. Bias reduction does not guarantee an accuracy gain. The strong persistence baseline and failed replication are retained in the report evidence. See [cross-dataset plot](figures/paper/06_cross_dataset_replication.pdf), [every paired seed](figures/paper/07_paired_seed_replication.pdf), and [full numeric comparison](results/etth2_v1/cross_dataset_comparison.csv).

### Limitations and failure analysis

- Intervals are marginal future-observation intervals, not parameter confidence intervals or simultaneous trajectory bands. High coverage alone can result from excessive width; width and interval score must also be assessed.
- Overlapping test windows are dependent. Seed SD describes training variability, not a future-data confidence interval. Bootstrap sensitivity intervals condition on the observed fits and depend on temporal assumptions.
- Ensemble members can share systematic errors. Historical volatility groups do not identify every future regime change. Distribution shift and optimization effects are possible explanations, not established causes.
- The anchor is a diagnostic use of last-value subtraction/restoration, related to NLinear; it is not claimed as a new normalization algorithm. Its risk-retention curves have not been evaluated, so no improved risk-ranking claim is made for it.
- Two related ETT datasets and three repetitions do not establish general superiority, conditional calibration, or stable out-of-domain performance. The disclosed failure illustration is outcome-selected, not a representative random forecast.

## Reproduce

Run commands from the repository root. The recorded environment is **Python 3.12.14, PyTorch 2.15.0, macOS arm64 CPU, two threads**. `requirements-lock.txt` records that environment; `requirements.txt` gives supported package ranges. Other platforms/hardware may produce different training trajectories and timings. Data downloads require `curl`.

### 1. Inspect results and regenerate figures without training

All published tables and figures are included. To regenerate them:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-plot.txt
.venv/bin/python scripts/check_release.py
.venv/bin/python scripts/make_figures.py
.venv/bin/python scripts/make_tables.py
```

This path needs only NumPy/Matplotlib and the included `results/`: no raw data, weights, PyTorch or GPU. Figure captions, sources and limitations are in [the figure guide](docs/FIGURE_GUIDE.md). Paper figures have vector PDF and PNG versions; [LaTeX tables](tables/README.md) are generated from CSVs.

### 2. Run tests and one real training batch

```bash
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run_smoke.py --download --output-dir runs/grading_smoke
```

The smoke run performs one update for **each** head, restores checkpoints, and exports original-scale validation-batch predictions. It demonstrates the pipeline, not model quality; its output directory must be new or empty. The local suite passed 36 tests. In a checkout without ETTh2.csv, its real-snapshot test is skipped; the remaining tests use small fixtures.

### 3. Reproduce all three experiment stages

In a fresh checkout, run in this order; later stages reference earlier protocols and checkpoints:

```bash
.venv/bin/python -u run_experiment.py --download --output-dir runs/project_v1
.venv/bin/python -u run_anchor_experiment.py --output-dir runs/anchor_v1
.venv/bin/python -u run_etth2_experiment.py --download --output-dir runs/etth2_v1
```

These are full multi-fit experiments. The programs write frozen protocols, histories, checkpoints, full predictions and evaluations under `runs/`. An existing experiment directory requires `--resume` and matching frozen settings. Keep the included `results/` as the recorded submission evidence; generating new runs does not automatically replace it.

### 4. Audit the exact recorded artifacts

Full weights, raw snapshots and forecast arrays are excluded from ordinary Git commits. The local `handoff/full_artifacts.zip` restores `data/` and all three `runs/` directories. **It is not hosted by this repository yet**; the submission checklist requires making it available to the instructor if exact-checkpoint auditing is needed. A clone alone supports result inspection, plot regeneration, tests and retraining.

After obtaining and restoring that bundle at the repository root:

```bash
.venv/bin/python verify_results.py
.venv/bin/python verify_anchor_results.py
.venv/bin/python verify_etth2_results.py
```

The saved-artifact audits passed after relocation: **27 recorded checkpoints and 315,177 exported CSV rows** were checked across the three stages. See [validation details](docs/RELEASE_VALIDATION.md). Public JSON metadata are path-normalized projections; use the original bundle protocols for these audits.

## Repository map

| Path | Purpose |
|---|---|
| `forecasting/models.py`, `losses.py`, `distributions.py`, `anchor.py` | Architecture, heads, objectives, ensemble aggregation and anchor variants |
| `forecasting/data.py`, `windows.py`, `etth2_data.py` | Pinned data, train-only scaling, chronological windows and audits |
| `forecasting/training.py`, `engine.py`, `export.py`, `anchor_training.py` | Training, checkpoint restoration and prediction export |
| `forecasting/evaluation.py`, `metrics.py`, `anchor_analysis.py`, `etth2_analysis.py` | Baselines, metrics, retention, ablations and replication |
| `run_*.py`, `config*.json`, `verify*.py` | Runnable experiments, exact settings and independent artifact checks |
| `tests/`, `requirements*.txt`, `.python-version` | Numerical/leakage/pipeline tests and environment definitions |
| `results/`, `figures/`, `tables/` | All-seed scalar evidence and publication assets |
| `scripts/` | Result export, plots, tables, release checks and artifact packaging |
| `docs/`, `data/README.md` | Interpretation, provenance, figure captions, submission and team guidance |

The public payload is approximately 5 MiB. `.gitignore` excludes `.venv/`, raw data, `runs/`, caches and handoff ZIPs. Frozen source paths are preserved for reproducibility. See the [submission checklist](docs/SUBMISSION_CHECKLIST.md) for upload scope and remaining submission items; [HANDOFF.md](HANDOFF.md) and the [paper outline](docs/PAPER_OUTLINE.md) support team writing.

## References

- Nie et al., *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*, ICLR 2023 — patch-based forecasting inspiration.
- Lakshminarayanan et al., *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017 — ensemble uncertainty.
- Zeng et al., *Are Transformers Effective for Time Series Forecasting?*, AAAI 2023 — last-value subtraction/restoration motivation.
- Zhou et al., *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*, AAAI 2021 — ETT data source.

Bibliographic entries and source links are in [references.bib](docs/references.bib). Standard components and related normalization ideas are attributed to their sources; the contribution is the controlled empirical question, diagnosis and replication.
