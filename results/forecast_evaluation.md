# Oil temperature forecast evaluation on ETTh1 and ETTh2

**Narrow intervals helped identify accurate one-hour forecasts. At 24 and 96 hours, the narrowest intervals selected larger errors on average.** This pattern held for all three neural methods at 20% retention. The evaluation uses the local [ETTh1 experiment](../runs/project_v1/protocol.json), [anchor comparison](../runs/anchor_v1/protocol.json) and [ETTh2 replication](../runs/etth2_v1/protocol.json).

## Data and forecast design

We used 96 hours of observed oil temperature (OT) and six electrical load variables to predict the next 96 hourly OT values. Each dataset contains 17,420 consecutive hours. We fitted each feature's mean and population standard deviation on training observations from that dataset.

| Chronological split | Hours | Forecast origins |
|---|---:|---:|
| Training, 60% | 10,452 | 10,261 |
| Validation, 20% | 3,484 | 3,389 |
| Test, 20% | 3,484 | 3,389 |

For the first ETTh1 validation forecast, the input runs from September 5, 2017 at noon through September 9 at 11 AM. The targets run from September 9 at noon through September 13 at 11 AM. The observed context may cross a split boundary. All 96 targets remain inside one split.

Each [Transformer](../figures/architecture.pdf) processes six 16-hour patches with two encoder layers. One model learns the 5th, 50th and 95th percentiles with pinball loss. A second learns a Gaussian mean and variance with negative log-likelihood. The ensemble combines three Gaussian distributions with equal weights and obtains its quantiles from the mixture. Gaussian seed groups are (0, 1, 2), (3, 4, 5) and (6, 7, 8). The single model uses each group's first seed. The quantile runs use 0, 3 and 6.

The seasonal baseline repeats the last 24 observed temperatures four times. At each lead time we add the 5th and 95th percentiles of the signed training errors to the repeated value. Those offsets are about -6.05 and +4.85 at 24 hours. The [seasonal scores](etth1_seasonal_scores.csv) include validation and test metrics by volatility group. The point-only baseline in the original training pipeline provides an independent MAE check.

## Test results

The [full-precision table](etth1_model_comparison.csv) averages three repetitions for each neural model. MAE measures the absolute error of the median or baseline forecast. Coverage measures the fraction inside the central 90% interval. The interval score equals width plus 20 times the distance of a miss from the nearest bound. Lower MAE and interval score are better. All values except coverage use original OT units.

| Hours ahead | Method | MAE | Coverage | Width | Interval score |
|---:|---|---:|---:|---:|---:|
| 1 | Seasonal | 1.716 | 97.1% | 10.90 | 11.43 |
| 1 | Quantile | 1.179 | 80.7% | 3.97 | 6.92 |
| 1 | Single Gaussian | 0.944 | 92.4% | 4.48 | 5.52 |
| 1 | Gaussian ensemble (3) | 0.892 | 96.7% | 5.28 | 5.76 |
| 24 | Seasonal | 1.721 | 97.1% | 10.90 | 11.43 |
| 24 | Quantile | 2.737 | 65.9% | 6.51 | 22.07 |
| 24 | Single Gaussian | 2.721 | 64.6% | 6.45 | 23.54 |
| 24 | Gaussian ensemble (3) | 2.710 | 71.5% | 7.86 | 20.69 |
| 96 | Seasonal | 2.901 | 95.9% | 15.26 | 16.57 |
| 96 | Quantile | 3.881 | 52.5% | 7.28 | 35.43 |
| 96 | Single Gaussian | 3.646 | 52.8% | 6.62 | 32.72 |
| 96 | Gaussian ensemble (3) | 3.679 | 61.4% | 8.20 | 29.30 |

Among these four methods, the three-member ensemble had the lowest one-hour MAE. The separate [persistence baseline](../runs/project_v1/main_results.csv), which repeats the latest observation without producing an interval, achieved a lower one-hour MAE of 0.452. At 24 and 96 hours, the seasonal baseline had the lowest MAE and interval score among the four methods despite its wider intervals. At 24 hours the ensemble beat the quantile model by just 0.027 MAE. The paired 96-hour block range for ensemble minus quantile MAE was [-0.095, +0.045], so the local data give no clear 24-hour accuracy advantage.

At 96 hours the ensemble improved interval score over the single Gaussian by 3.42, with a paired range of [-5.49, -1.55] for the difference. The corresponding MAE difference was +0.032 with a range of [-0.112, +0.187]. [Paired resampling](../runs/project_v1/paired_block_bootstrap.csv) used 500 circular block draws of 96 or 168 consecutive origins because neighboring forecast windows overlap. These ranges describe uncertainty conditional on the trained models.

## Can interval width rank forecasts?

![Forecast selection by interval width](../figures/etth1_risk_retention.png)

For each model and horizon we compared width-ranked forecasts with 200 random subsets of the same size. Keeping the 678 narrowest ensemble intervals gave the following [mean absolute errors](../runs/project_v1/risk_retention.csv).

| Lead | Narrowest 20% | Random 20% |
|---|---:|---:|
| 1 hour | 0.70 | 0.89 |
| 24 hours | 3.91 | 2.71 |
| 96 hours | 4.73 | 3.68 |

Coverage and ranking answer different questions. At 24 hours the seasonal baseline covered 97.1% of observations, yet its constant width at that horizon gives no way to choose among forecasts.

## One 24-hour miss

![A high-volatility ensemble forecast with its 24-hour miss marked](../figures/etth1_interval_miss.png)

The [first qualifying case](../runs/project_v1/etth1_interval_miss_summary.json) in ensemble repetition 0 was issued on March 5, 2018 at 03:00. The 24-hour median was 6.49 with bounds [3.00, 11.42]. The observed OT was 1.90, about 1.11 below the lower bound. This example was selected because the interval missed.

High volatility means that the population standard deviation of the preceding 23 hourly OT changes exceeded the training origins' 80th percentile, 1.22524. The [forecast trajectories](../runs/project_v1/etth1_interval_miss_forecasts.csv) show the following 96 hours for this case. At the 24-hour lead, the [individual forecasts](../runs/project_v1/predictions_test_h1_h24_h96.csv.gz) and [per-run scores](../runs/project_v1/metrics_by_run.csv) show how often the ensemble missed.

| Repetition | High-volatility misses | High-volatility coverage | Ordinary coverage |
|---|---:|---:|---:|
| 0 | 41 of 120 | 65.8% | 70.8% |
| 1 | 30 of 120 | 75.0% | 69.3% |
| 2 | 24 of 120 | 80.0% | 74.2% |

All high-volatility misses in these repetitions were observations below the lower bound. High-volatility coverage was lower than ordinary coverage only in repetition 0. The example illustrates overprediction, but the comparison does not establish that volatility caused it. Each repetition uses the same 120 high-volatility and 3,269 ordinary origins, and neighboring windows overlap.

## Does an anchor improve the forecasts?

The relative anchor centers only historical OT on the last observation and adds that observation back to the predicted mean. The [ETTh1 diagnostic](../runs/anchor_v1/comparison_h1_h24_h96.csv) followed inspection of the original test failures, so it is exploratory. For the [ETTh2 replication](../runs/etth2_v1/cross_dataset_comparison.csv) we trained fresh weights and scalers with a fixed design.

| Test MAE | Lead | Original Gaussian | Relative anchor | Persistence |
|---|---:|---:|---:|---:|
| ETTh1 | 24h | 2.72 | 1.97 | 1.72 |
| ETTh1 | 96h | 3.65 | 2.84 | 2.90 |
| ETTh2 | 24h | 4.78 | 4.42 | 3.50 |
| ETTh2 | 96h | 6.83 | 6.96 | 6.17 |

At 96 hours on ETTh2, absolute bias improved for all three seeds, while MAE improved for [only one seed](../runs/etth2_v1/stability_by_dataset.csv). The 96-hour block range for the MAE change was [-1.19, +1.42]. The results do not establish a consistent long-horizon benefit across transformers.

## Training stability

![Validation scores and selected epochs](../figures/anchor_validation_curves.png)

The panels use different vertical scales. Circles identify the lowest validation interval scores averaged over all 96 horizons. Training ended after six consecutive epochs without an improvement of more than 0.00001. Each selected checkpoint reproduced its validation score.

All three ETTh1 relative-anchor models selected epoch 1. Their coverage over all validation horizons was 91.3% to 92.7%. On ETTh2 the selected epochs were 6, 6 and 1, with coverage of 89.4%, 69.9% and 44.0%. This sensitivity to training seed limits confidence in interval calibration. These are validation measurements. The test comparison above uses only the selected checkpoints.
