<div style="line-height: 20px; widows: 3; orphans: 3;">

<div style="text-wrap: balance;">

# **When do prediction intervals identify unreliable forecasts?**

</div>

**ENM 5310 final project · Forecasting oil temperature in electrical transformers**

Tianyu Chen, Fanqing Cong, and Jim Zhang

[Link to Project Repository](https://github.com/andy4812/neural-network)

<a id="sec:introduction"></a>

## **1. Introduction**

An operator reviewing oil temperature forecasts for an electrical transformer might start with the widest prediction intervals and accept the narrowest ones automatically. That strategy depends on a simple assumption. **At a given forecast horizon, do the narrowest intervals identify forecasts with smaller errors than a random sample of the same size?**

We used four days of temperature and electrical load measurements to predict the next four days of oil temperature. At leads of 1, 24 and 96 hours, we compared a daily seasonal baseline with a quantile Transformer, a single Gaussian Transformer and an ensemble of three Gaussian Transformers.

Two properties matter for this decision. **Coverage** measures how often the observed temperature falls inside its prediction interval. **Ranking** measures how well interval width distinguishes smaller errors from larger ones. A model can achieve high coverage with intervals of constant width, yet give an operator no guidance about which forecasts to review.

The answer depended on the horizon. For the three-member Gaussian ensemble, selecting the narrowest 20% of intervals reduced mean absolute error (MAE) from 0.89 to 0.70 at one hour. At 24 hours, the same rule raised MAE from 2.71 to 3.91. Only 41.3% of the selected observations fell inside their nominal 90% intervals. We then examined the direction of the misses and tested whether predicting changes from the latest temperature improved accuracy on both ETTh1 and ETTh2.

<a id="sec:data"></a>

## **2. Dataset and forecasting task**

### **Measurements and forecast windows**

We used two hourly series from the Electricity Transformer Temperature dataset introduced by Zhou et al. (2021). ETTh1 and ETTh2 each contain 17,420 consecutive observations from July 2016 through June 2018. We used ETTh1 for the main study and reserved ETTh2 for the follow-up experiment on forecasting temperature changes.

Each observation contains oil temperature (OT) and six electrical load measurements (HUFL, HULL, MUFL, MULL, LUFL and LULL). We issued a forecast every hour. At each issue time $t$, also called the forecast origin, the model took the 96 observations from $t-95$ through $t$ as input and predicted OT for hours $t+1$ through $t+96$ in a single pass.

<div style="break-inside: avoid; page-break-inside: avoid;">

### **Chronological split and preprocessing**

We split each series in chronological order (Table 1). For each feature, we subtracted its training mean and divided by its training population standard deviation. We estimated these quantities separately for each dataset and converted all predictions back to the original OT units before scoring. We verified that observations were complete, consecutive and one hour apart.

**Table 1.** *Chronological split and eligible forecast origins*

| Split | Observation period | Hours | Eligible forecast origins |
|---|---|---:|---:|
| Training (60%) | Jul 1, 2016 00:00 to Sep 9, 2017 11:00 | 10,452 | 10,261 |
| Validation (20%) | Sep 9, 2017 12:00 to Feb 1, 2018 15:00 | 3,484 | 3,389 |
| Test (20%) | Feb 1, 2018 16:00 to Jun 26, 2018 19:00 | 3,484 | 3,389 |

*Note.* Counts are per dataset. ETTh1 and ETTh2 use the same split dates and hourly spacing.

</div>

Each 96-hour target window had to fit entirely within one split. Earlier observations remained available as input. For example, the first validation forecast used data from September 5, 2017 at 12:00 through September 9 at 11:00. It predicted temperatures from September 9 at 12:00 through September 13 at 11:00. This rule lets us forecast the first hour of validation while keeping every validation target out of training.

### **Prediction target and interval**

At each lead $h$, the neural models estimate the 5th, 50th and 95th percentiles of future OT. We use the median as the point forecast and the two outer percentiles as the bounds of a central 90% prediction interval $[L_h,U_h]$. Its width is $W_h=U_h-L_h$. The 90% target applies to each lead separately. The probability that all 96 observations stay within the plotted band can be considerably lower.

<a id="sec:methods"></a>

## **3. Forecasting methods**

### **Shared patch-based Transformer**

We adapted the patching approach of Nie et al. (2023) to combine temperature and load measurements within each patch. We divided the 96-hour history into six consecutive 16-hour patches. Each contains 112 values from the seven input channels. A linear layer projects each patch to 64 features, and a learned position embedding encodes its place in the sequence.

Two Transformer blocks process the six historical patches. Each block uses four attention heads, a 256-unit feed-forward layer, GELU activations and 0.1 dropout. We apply layer normalization before each attention and feed-forward operation. The output head takes the flattened vector of 384 features and produces forecasts for all 96 leads (Figure 1).

<div style="break-inside: avoid; page-break-inside: avoid;">

**Figure 1.** *Transformer architecture and relative anchor*

<div style="max-width: 90%; margin: auto;">

![Six historical patches feed either a quantile head or a Gaussian head. The relative anchor adds the last observed temperature to a predicted change.](figures/architecture.png)

</div>

*Note.* Panel A shows the shared architecture and the two alternative output heads. Each model learns its own weights. Panel B shows how the relative anchor converts a predicted temperature change into a forecast.

</div>

### **Direct quantile prediction**

At each lead, the quantile head predicts a median and two gaps. A softplus transformation makes each gap positive. Subtracting the first gap from the median gives the lower bound, and adding the second gives the upper bound. This construction keeps the quantiles ordered while allowing the interval to be asymmetric.

For quantile level $\tau$, prediction $q_\tau$ and observation $y$, we define the residual as $e=y-q_\tau$. The pinball loss is

$$
\ell_\tau(e)=\max\{\tau e,(\tau-1)e\}.
$$

We averaged the loss over examples, forecast leads and $\tau \in \{0.05,0.50,0.95\}$. At the 95th percentile, for instance, the loss penalizes an underestimate 19 times as heavily as an overestimate of the same size.

### **Single Gaussian model and deep ensemble**

The Gaussian head predicts a mean $\mu$ and a variance $v$ at each lead. We applied softplus to the raw variance output and added $10^{-6}$ to keep it positive. Omitting an additive constant, the Gaussian negative log-likelihood for one observation is

$$
\ell_{\mathrm{G}}(y,\mu,v)=\tfrac12\log v+\frac{(y-\mu)^2}{2v}.
$$

For a single Gaussian, the median equals the mean and the central 90% interval is approximately $\mu \pm 1.645\sqrt{v}$. Following Lakshminarayanan et al. (2017), we trained Gaussian models independently and gave their predictive distributions equal weight. For $M$ members, the cumulative distribution function of the resulting mixture is

$$
F(z)=\frac{1}{M}\sum_{m=1}^{M}\Phi\!\left(\frac{z-\mu_m}{\sqrt{v_m}}\right),
$$

where $\Phi$ is the standard normal cumulative distribution function. We solved $F(z)=\tau$ numerically to obtain each mixture quantile. The mixture variance is the sum of the average variance within members and the variance of their means. This second term captures disagreement. If all members overpredict by a similar amount, their agreement can still produce a narrow interval.

<a id="sec:design"></a>

## **4. Experimental design**

### **Seasonal and persistence baselines**

The seasonal baseline repeats the last 24 observed temperatures four times. To construct an interval at each lead, we computed the 5th and 95th percentiles of the training residuals (observation minus seasonal forecast) and added those offsets to the repeated value. At 24 hours, the offsets were approximately −6.05 and +4.85 OT units. Because these offsets are fixed within a lead, every seasonal forecast at that lead has the same interval width.

Persistence repeats the latest observed temperature at every lead. At 24 and 96 hours, both baselines return the temperature observed at the forecast origin because each lead spans a whole number of days. We evaluated persistence as a point forecast only.

### **Training and ensemble size**

We trained nine Gaussian models in three groups. Runs 0, 1 and 2 used seeds (0, 1, 2), (3, 4, 5) and (6, 7, 8), respectively. Within each run, we evaluated the first member alone, the first two together and all three together. Reusing the first member isolates the effect of adding independently trained models while holding the architecture, loss and data fixed. We also trained three quantile models with seeds 0, 3 and 6.

We used AdamW with a learning rate of 0.001, weight decay of 0.0001, batches of 64 and a gradient norm limit of 1. After each epoch, we averaged the validation interval score across all 96 leads. We kept the best checkpoint and stopped after 40 epochs or six consecutive epochs without an improvement greater than $10^{-5}$, whichever came first.

### **Evaluation metrics**

We measured point accuracy with MAE and examined the direction of errors using the mean signed error (forecast minus observation). A positive mean indicates overprediction. For intervals, we measured coverage, mean width and mean interval score. For an observation $y$ and a nominal 90% interval $[L,U]$, the score is

$$
\mathrm{IS}_{90}(L,U;y)=(U-L)+20\max(L-y,0)+20\max(y-U,0).
$$

When the interval covers the observation, the score equals its width. A miss adds 20 times the distance to the nearest bound. Lower scores are better. This penalty makes it possible to compare a wide interval that covers most observations with a narrower interval that misses more often.

Forecasts issued one hour apart share 95 of their 96 input hours. To preserve this dependence when comparing models, we first averaged the paired differences at each origin across runs. We then drew 500 circular block bootstrap samples using blocks of 96 consecutive origins and repeated the analysis with 168-hour blocks. The reported ranges span the 2.5th to 97.5th percentiles of the bootstrap estimates, conditional on the fitted models.

### **Selecting forecasts by interval width**

We use **retention** for the fraction of forecasts accepted and **coverage** for the fraction of observations that fall inside their intervals. Within each neural method, run and lead, we ranked forecasts from narrowest to widest. We retained the first 20%, 40%, 60%, 80% and 100% and measured MAE in each subset. At each retention level, we compared that MAE with the average from 200 random subsets of the same size. A useful ranking should yield lower MAE than random selection.

We also tested whether recent volatility could warn of a miss. At each origin we calculated the population standard deviation of the 23 hourly temperature changes in the preceding 24 observations. We classified an origin as highly volatile if this value exceeded 1.22524 OT units, the 80th percentile across ETTh1 training origins. We kept the threshold fixed during testing.

### **Follow-up experiment on temperature changes**

The original ETTh1 forecasts frequently overestimated temperature. This prompted an exploratory test of whether a Gaussian model could predict changes more accurately than absolute levels. Inspired by Zeng et al. (2023), we subtracted the last observed OT from the temperature history, kept the load inputs unchanged and added the last OT back to the predicted mean (Figure 1B). This **relative anchor** adds no trainable parameters. An output-only control added the last OT to the prediction without centering the history.

We then fixed the design and compared the original Gaussian with the relative anchor on ETTh2. We fitted new scalers and model weights using ETTh2 data. Within each dataset, we paired the models by seed and initial weights. Across all experiments, the 27 fits comprise 12 primary fits, nine ETTh1 follow-up fits including three control replays, and six ETTh2 fits. Each comparison uses three runs.

<a id="sec:results"></a>

## **5. Results**

### **Forecast accuracy and interval quality**

The best-performing method depended on the lead and on how we scored the forecast. At one hour, the three-member ensemble had the lowest MAE among the four methods that produced intervals. The single Gaussian achieved the best interval score. At 24 and 96 hours, the seasonal baseline led on both measures.

<div style="break-inside: avoid; page-break-inside: avoid;">

**Table 2.** *Forecast accuracy and 90% interval quality on ETTh1*

| Lead | Method | MAE | Coverage | Mean width | Interval score |
|---:|---|---:|---:|---:|---:|
| 1 h | Seasonal | 1.716 | 97.1% | 10.90 | 11.43 |
| 1 h | Quantile | 1.179 | 80.7% | 3.97 | 6.92 |
| 1 h | Single Gaussian | 0.944 | 92.4% | 4.48 | **5.52** |
| 1 h | Gaussian ensemble (3) | **0.892** | 96.7% | 5.28 | 5.76 |
| 24 h | Seasonal | **1.721** | 97.1% | 10.90 | **11.43** |
| 24 h | Quantile | 2.737 | 65.9% | 6.51 | 22.07 |
| 24 h | Single Gaussian | 2.721 | 64.6% | 6.45 | 23.54 |
| 24 h | Gaussian ensemble (3) | 2.710 | 71.5% | 7.86 | 20.69 |
| 96 h | Seasonal | **2.901** | 95.9% | 15.26 | **16.57** |
| 96 h | Quantile | 3.881 | 52.5% | 7.28 | 35.43 |
| 96 h | Single Gaussian | 3.646 | 52.8% | 6.62 | 32.72 |
| 96 h | Gaussian ensemble (3) | 3.679 | 61.4% | 8.20 | 29.30 |

*Note.* Each lead includes 3,389 forecast origins. Neural results average three runs. MAE, width and interval score use original OT units. Bold values mark the lowest MAE and interval score at each lead.

</div>

At one hour, the single Gaussian covered 92.4% of observations with a mean width of 4.48. Widening the interval to 5.28 on average raised ensemble coverage to 96.7%, but the extra width outweighed the reduction in miss penalties. If only the point forecast matters, persistence performed best at this lead, with an MAE of 0.452.

At 24 hours, the seasonal baseline covered 97.1% of observations, compared with 71.5% for the ensemble. The seasonal intervals were about three units wider, but the average penalty for misses was over 12 units smaller. This explains why the seasonal baseline achieved the better interval score despite its wider intervals.

Among the neural models, the ensemble had a small advantage at 24 hours. Its MAE was 0.027 lower than that of the quantile model. The bootstrap range for ensemble minus quantile MAE was [−0.095, +0.045] using 96-hour blocks, so the data provide little evidence that this advantage would persist.

<div style="break-inside: avoid; page-break-inside: avoid;">

### **Can interval width identify the most accurate forecasts?**

**Figure 2.** *Mean absolute error by fraction of forecasts retained on ETTh1*

![Nine retention curves for quantile, single Gaussian and ensemble forecasts at 1, 24 and 96 hours. At 20% retention all three methods beat random selection only at one hour.](figures/etth1_risk_retention.png)

*Note.* Each colored curve starts with the narrowest 20% of intervals and adds progressively wider ones. Points below the dashed line indicate lower MAE than random selection. The vertical scale differs across leads.

</div>

At 20% retention, all three neural methods showed the same pattern on average (Figure 2). Selecting narrow intervals reduced MAE at one hour and increased it at both longer leads. For the three-member ensemble, this reversal occurred in every run. At 24 hours the rule selected forecasts with an MAE of 3.91, compared with 2.71 under random selection (Table 3).

<div style="break-inside: avoid; page-break-inside: avoid;">

**Table 3.** *Forecast selection and interval coverage at 20% retention*

| Lead | Random 20% MAE | Narrowest 20% MAE | Overall coverage | Narrowest 20% coverage |
|---:|---:|---:|---:|---:|
| 1 h | 0.89 | 0.70 | 96.7% | 96.7% |
| 24 h | 2.71 | 3.91 | 71.5% | 41.3% |
| 96 h | 3.68 | 4.73 | 61.4% | 33.4% |

*Note.* The three-member ensemble retained 678 of 3,389 forecasts per lead in each run. Coverage refers to the nominal 90% intervals.

</div>

The selected forecasts also tended to be too high. At 24 hours the mean signed error rose from +1.87 OT units across all forecasts to +3.62 in the narrowest fifth. Coverage fell by 30.2 percentage points, from 71.5% to 41.3%. At 96 hours, roughly two out of three observations in the narrowest fifth fell outside their intervals.

### **What does adding ensemble members improve?**

At 96 hours, most of the improvement came from adding the second member. It reduced the interval score by 3.00 points. The third member reduced it by a further 0.42 (Table 4).

<div style="break-inside: avoid; page-break-inside: avoid;">

**Table 4.** *Gaussian ensemble performance at 96 hours and computational cost*

| Members | Parameters | MAE | Coverage | Interval score | Training (s) | Prediction (ms/batch) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 181,504 | 3.646 | 52.8% | 32.72 | 25.9 | 1.62 |
| 2 | 363,008 | 3.666 | 60.2% | 29.72 | 45.4 | 24.55 |
| 3 | 544,512 | 3.679 | 61.4% | 29.30 | 67.2 | 29.02 |

*Note.* Values average three runs. Training time sums the member fits within each run. Prediction time covers all 96 leads and averages 20 batches of 64 windows per run on two CPU threads. It includes mixture inversion and excludes file I/O.

</div>

Compared with one Gaussian, the three-member ensemble reduced the interval score by 3.42. The 96-hour block bootstrap range for this change was [−5.49, −1.55]. The MAE change was +0.032, with a range of [−0.112, +0.187]. Using 168-hour blocks gave the same conclusions. Thus, the extra computation improved interval quality while leaving point accuracy nearly unchanged. Even with three members, coverage reached only 61.4%.

### **Does the relative anchor improve accuracy on a second dataset?**

On ETTh1, adding the latest temperature to the output reduced MAE from 2.72 to 2.21 at 24 hours and from 3.65 to 3.35 at 96 hours. Centering the temperature history as well reduced MAE further, to 1.97 and 2.84. Only at 96 hours did this relative anchor outperform persistence (Table 5).

On ETTh2, the relative anchor again improved 24-hour MAE, although persistence remained more accurate. At 96 hours, the original Gaussian had an MAE of 6.83 and the anchored model had an MAE of 6.96. The 96-hour block bootstrap range for the change was [−1.19, +1.42].

<div style="break-inside: avoid; page-break-inside: avoid;">

**Table 5.** *Test MAE for the original Gaussian, relative anchor and persistence*

| Dataset | Lead | Original Gaussian | Relative anchor | Persistence |
|---|---:|---:|---:|---:|
| ETTh1 | 24 h | 2.72 ± 0.17 | 1.97 ± 0.13 | 1.72 |
| ETTh1 | 96 h | 3.65 ± 0.24 | 2.84 ± 0.14 | 2.90 |
| ETTh2 | 24 h | 4.78 ± 0.23 | 4.42 ± 0.02 | 3.50 |
| ETTh2 | 96 h | 6.83 ± 0.40 | 6.96 ± 0.57 | 6.17 |

*Note.* Gaussian results show the mean ± standard deviation across three paired seeds. Persistence is deterministic.

</div>

The ETTh2 results show why bias and MAE can move in different directions. At 96 hours, the mean signed error across runs shifted from +2.94 to −1.33 OT units. The anchor reduced the magnitude of the bias in all three runs, but it reduced MAE in only one. Overestimates and underestimates can cancel when we average signed errors. Both contribute to MAE.

The selected checkpoints also varied across seeds. On ETTh1, all three relative-anchor models reached their best validation interval score at epoch 1. On ETTh2, the selected epochs were 6, 6 and 1. With only three runs, we have limited evidence about how reliably the anchor will improve forecasts after retraining.

<a id="sec:discussion"></a>

## **6. Failure analysis and conclusions**

### **Can recent volatility flag 24-hour misses?**

We returned to the three-member ensemble on ETTh1 to examine the 24-hour errors in detail. Mean signed error ranged from +1.44 to +2.11 OT units across runs. Among observations that fell outside the interval, 86.0% to 99.7% were below the lower bound. Could an operator have anticipated these misses from the previous day’s temperature fluctuations?

Only 120 of the 3,389 test origins (3.5%) exceeded the volatility threshold derived from training data. We compared these forecasts with the 3,269 remaining origins, which we call the ordinary group.

<div style="break-inside: avoid; page-break-inside: avoid;">

**Table 6.** *ETTh1 ensemble performance at 24 hours by volatility group*

| Run | High-volatility misses | Coverage, high | Coverage, ordinary | MAE, high | MAE, ordinary |
|---:|---:|---:|---:|---:|---:|
| 0 | 41 of 120 | 65.8% | 70.8% | 2.73 | 2.81 |
| 1 | 30 of 120 | 75.0% | 69.3% | 2.43 | 2.58 |
| 2 | 24 of 120 | 80.0% | 74.2% | 2.71 | 2.75 |

*Note.* Each run uses the same 120 high-volatility and 3,269 ordinary origins.

</div>

Every high-volatility miss fell below the predicted 5th percentile. Yet coverage was lower in the high-volatility group only in run 0. The high-volatility group also had slightly lower MAE in all three runs. Recent volatility alone therefore gave little guidance about which forecasts would be least accurate.

Matching forecasts by issue time revealed how concentrated the misses were. Of the 120 high-volatility origins, 45 missed in at least one run and 19 missed in all three. Those 19 origins fell into just two periods in 2018, from 03:00 to 18:00 on March 5 and from 18:00 to 20:00 on May 17. Adjacent forecasts shared almost all of their input history. The two episodes give us little information about how often such failures recur.

### **A wider interval still missed the March 6 observation**

To illustrate the direction of the errors, we selected the first high-volatility miss in run 0. At 03:00 on March 5, 2018, the last observed OT was 2.251. The seasonal model repeated that value for the same hour the next day. The observed OT fell to 1.899, giving the seasonal model an absolute error of 0.352. The ensemble predicted a rise to 6.491 and overshot the observation by 4.592 units.

<div style="break-inside: avoid; page-break-inside: avoid;">

**Figure 3.** *ETTh1 ensemble forecast issued on March 5, 2018 at 03:00*

![The March 5 ensemble forecast and the 24-hour intervals from three models. All lower bounds exceed the observation of 1.899.](figures/etth1_case24.png)

*Note.* Panel A marks the 24-hour target on the observed trajectory for run 0. In panel B, dots mark forecast medians, bars span the 5th to 95th percentiles and the red dashed line marks the observed temperature.

</div>

Figure 3B shows why adding members failed to cover the observation. The single Gaussian was the first member of the ensemble. Adding two members widened the interval from 6.10 to 8.41 units. The upper bound rose from 9.03 to 11.42 and the lower bound also rose, from 2.927 to 3.004. The observation ended up 1.105 units below the ensemble’s lower bound. The ensemble missed in all three runs, even though the single Gaussian covered the observation in run 2.

We chose this forecast because we knew it had missed. Its width was near the middle of the 24-hour distribution in run 0, with 1,691 of 3,389 intervals narrower. It illustrates how a wider interval can extend in the wrong direction. The comparison of the narrowest fifth with random selection in Table 3 uses all eligible test origins.

<div style="break-inside: avoid; page-break-inside: avoid;">

### **Conclusions and limitations**

**Narrow intervals identified more accurate oil temperature forecasts only one hour ahead.** All three neural methods showed the same reversal on ETTh1. At 24 and 96 hours, selecting the narrowest 20% of intervals yielded larger errors than selecting the same number of forecasts at random.

For the three-member ensemble, selecting by width reduced mean absolute error by about 21% at one hour but increased it by 44% at 24 hours and 28% at 96 hours. At 24 hours, the ensemble often predicted temperatures that were too high. Its nominal 90% intervals covered 71.5% of observations overall and just **41.3% in the narrowest fifth**.

Adding ensemble members improved the average 96-hour interval score without making width a reliable guide to accuracy. At both longer horizons, repeating the previous day’s temperatures gave more accurate point forecasts than any of the three neural methods.

Mean oil temperature fell from 17.3 during training to 7.7 during testing. This shift may have contributed to overprediction, though one test period cannot establish the cause. Predicting changes from the latest temperature improved the single Gaussian model at both longer horizons on ETTh1. On ETTh2, the gain held only at 24 hours. We tested the width-based selection rule on ETTh1 alone.

**An operator should validate the review rule separately at each horizon before automating it.** Consider the ensemble’s day-ahead forecasts that the rule would have accepted automatically. In nearly six out of ten cases, the actual temperature fell outside the 90% prediction interval.

</div>

## **References**

Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *Advances in Neural Information Processing Systems, 30*, 6402–6413. <https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html>

Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with transformers. *The Eleventh International Conference on Learning Representations*. <https://openreview.net/forum?id=Jbdc0vTOcol>

Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are transformers effective for time series forecasting? *Proceedings of the AAAI Conference on Artificial Intelligence, 37*(9), 11121–11128. <https://doi.org/10.1609/aaai.v37i9.26317>

Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). Informer: Beyond efficient transformer for long sequence time-series forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence, 35*(12), 11106–11115. <https://doi.org/10.1609/aaai.v35i12.17325>

</div>
