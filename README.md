# When do forecast intervals identify unreliable predictions?

**ENM 5310 · Hourly oil-temperature forecasting with small Transformers**

The three-member ensemble's narrowest 20% of intervals identified smaller errors at one hour. At 24 and 96 hours, selecting the narrowest intervals increased mean absolute error compared with random selection. All figures and tables here use the completed local ETTh1 and ETTh2 experiments.

[Read the evaluation](results/forecast_evaluation.md) · [Compare methods](results/etth1_model_comparison.csv) · [View the architecture](figures/architecture.pdf)

![Forecast uncertainty and anchor results](figures/overview.png)

## Presentation guide

| Question | Evidence |
|---|---|
| How accurately do we forecast OT? | [Test results](results/etth1_model_comparison.csv) and [seasonal baseline by volatility](results/etth1_seasonal_scores.csv) |
| Can we rank forecasts by uncertainty? | [Retention curves](figures/etth1_risk_retention.png) and [source data](runs/project_v1/risk_retention.csv) |
| What does a missed interval look like? | [Annotated forecast](figures/etth1_interval_miss.png) and [subgroup counts](runs/project_v1/etth1_interval_miss_summary.json) |
| Does anchoring improve accuracy? | [ETTh1 comparison](runs/anchor_v1/comparison_h1_h24_h96.csv), [ETTh2 replication](runs/etth2_v1/cross_dataset_comparison.csv) and [seed stability](runs/etth2_v1/stability_by_dataset.csv) |
| How stable was training? | [Validation curves](figures/anchor_validation_curves.png) and [recorded training costs](runs/project_v1/model_cost.csv) |

## Part C · Explain a missed interval

Start with the [annotated forecast](figures/etth1_interval_miss.png) and [case summary](runs/project_v1/etth1_interval_miss_summary.json). The three-member ensemble issued this forecast on March 5, 2018 at 03:00. Its 24-hour interval missed the observation on March 6 at 03:00. The [96-hour trajectories](runs/project_v1/etth1_interval_miss_forecasts.csv) contain the quantile, single Gaussian and three-member ensemble predictions for this same case in repetition 0.

To verify the frequency, use the [compressed forecast CSV](runs/project_v1/predictions_test_h1_h24_h96.csv.gz). Filter to `method=gaussian_ensemble_m3`, `repeat=0`, `horizon=24` and `regime=high`. Of 120 observations, 41 fell below the lower bound (`y_true < q05`) and none exceeded the upper bound (`y_true > q95`). The [per-run metrics](runs/project_v1/metrics_by_run.csv) and [report](results/forecast_evaluation.md#one-24-hour-miss) show how coverage varied across repetitions. The 71.5% in overview panel A averages all test origins across three repetitions.

## Set up and rebuild from the saved models

The recorded environment was Windows x86-64, Python 3.13.0, PyTorch 2.15.0 CPU and two threads. From the repository root in PowerShell, create the environment once if needed.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Run the [test suite](tests/) and rebuild using the two [verified datasets](data/README.md) and the saved checkpoints.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -q
.\.venv\Scripts\python.exe -B scripts\rebuild.py
```

The [rebuild script](scripts/rebuild.py) verifies dataset and checkpoint hashes and replays the evaluation in temporary storage. It checks all 16 exports, including the decompressed forecast CSV, and validates the selected epochs and stopping rules before publishing any changes. Missing exports are restored. An existing export that disagrees stops the rebuild. Training times, checkpoint selections and the written report stay intact. The report describes this specific run.

For quick updates, [evaluate_etth1.py](scripts/evaluate_etth1.py) rebuilds the four-method comparison and seasonal scores. [make_figures.py](scripts/make_figures.py) rebuilds the charts and checks the saved validation scores.

## Train from scratch in a separate directory

The checkout includes the completed runs. To train independently, copy the code, configs and data into a new directory with no prior runs. Reuse the environment above. Different numerical environments can select different epochs.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$training = New-Item -ItemType Directory -Path ..\etth-training -ErrorAction Stop
Copy-Item -Path data,forecasting,scripts,*.py,config*.json -Destination $training.FullName -Recurse
Push-Location $training.FullName
try {
    foreach ($script in 'validate_data.py','run_experiment.py','run_anchor_experiment.py','run_etth2_experiment.py','scripts\rebuild.py') {
        & $python -B $script
        if ($LASTEXITCODE -ne 0) { throw "Failed to run $script" }
    }
} finally { Pop-Location }
```

The three stages run in order. The ETTh1 study fits 3 quantile and 9 Gaussian models. The anchor comparison fits 9 models, including 3 control replays. The ETTh2 replication fits 6 models from scratch. The later stages check the preceding protocols. Each stage writes raw experiment outputs to its own directory.

## Project structure

- `data/` contains the two hourly series and snapshot documentation.
- `forecasting/` implements data preparation, model fitting, prediction and scoring. [run_smoke.py](run_smoke.py) supplies device selection to the primary trainer and remains part of its frozen source list.
- `runs/` holds local model weights, training histories, selected validation predictions, evaluation tables and protocol checks.
- `scripts/`, `results/` and `figures/` contain the rebuild tools, presentation tables, written interpretation and exhibits.
- `tests/` contains unit tests and checks of the saved Part C evidence.

The [support archive](archive/README.md) keeps the original team comparison separate. Training, rebuilds and figures use the active workflow.

## Limitations and references

Intervals are marginal future-observation intervals, not simultaneous trajectory bands. High coverage alone can come from excessive width. Overlapping windows are dependent; seed SD is not a sampling confidence interval, and block-bootstrap intervals condition on the observed fits. Ensembles can share bias. Anchor risk-retention curves were not evaluated. Two related datasets do not establish general superiority or conditional calibration; possible failure mechanisms are hypotheses rather than established causes.

Related work: [PatchTST (Nie et al., ICLR 2023)](https://arxiv.org/abs/2211.14730), [Deep Ensembles (Lakshminarayanan et al., NeurIPS 2017)](https://arxiv.org/abs/1612.01474), [NLinear motivation (Zeng et al., AAAI 2023)](https://arxiv.org/abs/2205.13504), and [Informer / ETT (Zhou et al., AAAI 2021)](https://arxiv.org/abs/2012.07436). Standard patching and last-value subtraction/restoration are attributed to prior work; our contribution is the controlled empirical comparison, diagnosis and replication.
