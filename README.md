# When do prediction intervals identify unreliable forecasts?

Can a narrow prediction interval tell us when to trust a forecast? In this ENM 5310 project, we use 96 hours of temperature and electrical load measurements to forecast transformer oil temperature for the next 96 hours. We compare a seasonal baseline with quantile and Gaussian Transformers on ETTh1.

**Narrower intervals identified more accurate forecasts only at one hour.** At 24 and 96 hours, the three-member Gaussian ensemble made larger errors on average in its narrowest 20% of intervals than in a random sample of the same size.

[Full Report](REPORT.md)

## Repository guide

| Location | Contents |
|---|---|
| `data/` | ETTh1 and ETTh2 datasets and split definitions |
| `forecasting/` | Data preparation, models, training and scoring |
| `runs/` | Experiment settings, metrics and exported forecasts |
| `scripts/` and `tests/` | Evaluation, figure generation and automated checks |
| `results/` and `figures/` | Report tables and plots |
| `case_study/` | Analysis of a missed 24-hour forecast |

## Reproduce the results

Both datasets are included. From the repository root, open PowerShell and set up the environment with Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

The following commands create a separate folder beside the repository to preserve the original results. They run the ETTh1 study, the anchor comparison and the ETTh2 replication in order, then regenerate the tables and figures.

```powershell
$run = New-Item -ItemType Directory -Path ..\etth-replication -ErrorAction Stop
Copy-Item -Path data,forecasting,scripts,*.py,config*.json -Destination $run.FullName -Recurse -ErrorAction Stop

foreach ($script in 'run_experiment.py', 'run_anchor_experiment.py', 'run_etth2_experiment.py', 'scripts\rebuild.py') {
    .\.venv\Scripts\python.exe -B (Join-Path $run.FullName $script)
    if ($LASTEXITCODE -ne 0) { throw "Failed to run $script" }
}
```
