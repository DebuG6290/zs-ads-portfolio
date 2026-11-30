# NHS Prescription-Volume Forecasting

[Portfolio home](../../README.md) · [Policy comparison](../../results/forecast_policy_scorecard.csv) · [Individual predictions](../../results/forecast_predictions.csv)

Estimate monthly dispensed prescription items before the target month. The national evaluation covers **semaglutide, tirzepatide, liraglutide and dapagliflozin** in England. A separate panel evaluates the source-defined GLP-1 cohort in **30 consistently reported Integrated Care Boards**.

## Recompute the selection policy

From the portfolio root, use Python 3.12 and install the [shared requirements](../../requirements.txt). The saved forecast predictions let you compare policies without retraining the models.

~~~bash
python -m pip install -r requirements.txt
python -m projects.nhs_prescription_forecasting.policy --out outputs/forecast/policy
~~~

The command writes a scorecard, a model assignment for each series and horizon, and results by series. [Saved assignments](../../results/forecast_policy_assignments.csv) · [Saved by-series results](../../results/forecast_policy_by_series.csv)

## What the planner can know

- **Origin** is the month the forecast is made. **Target** is the month being forecast. With the assumed two-month publication lag, a May forecast for August uses observations through March.
- The benchmark walks forward for one- and three-month horizons. It compares the last available observation, the same month last year, damped Holt–Winters and LightGBM using history available at each cutoff.
- The selection policy uses six pre-holdout validation target months, December 2024 to May 2025. A series with fewer than four valid months falls back to the scope-level selection. The policy checks that validation observations were available at the first test cutoff and that candidates cover the same targets.
- The final evaluation uses twelve target months from October 2025 to September 2026. The lag is an evaluation assumption applied to an archived snapshot. [Source data and checksums](../../data/ATTRIBUTION.md#nhs-prescription-items)

## Held-out results

WAPE is the sum of absolute forecast errors divided by the sum of actual items. Lower values are better. High-volume series have more influence on the pooled score.

| Scope | Horizon | Best simple baseline | All LightGBM | Validation-selected model per series |
|---|---:|---:|---:|---:|
| Four medicines nationally | 1 month | 13.58% | **11.87%** | 13.58% |
| Four medicines nationally | 3 months | 17.92% | 15.42% | **15.31%** |
| Stable regional panel | 1 month | 12.48% | **10.59%** | 17.48% |
| Stable regional panel | 3 months | 17.47% | **16.20%** | 22.41% |

At three months nationally, per-series selection reduced WAPE from **17.92% to 15.31%**. It selected the last available month for semaglutide and liraglutide, and LightGBM for dapagliflozin and tirzepatide. All LightGBM performed better in both regional comparisons. The largest single national miss was an overforecast of approximately 671,000 August 2026 dapagliflozin items at the three-month horizon. A planning use case should review those individual errors alongside the pooled result. [Scorecard](../../results/forecast_policy_scorecard.csv) · [Forecast metrics and baseline names](../../results/forecast_metrics.json)

## Rerun the full backtest

~~~bash
python -m projects.nhs_prescription_forecasting.backtest --national-extra data/nhs_dapagliflozin_2026-09.csv --out outputs/forecast/backtest
python -m projects.nhs_prescription_forecasting.policy --predictions outputs/forecast/backtest/forecast_predictions.csv --out outputs/forecast/policy
~~~

| File | Role |
|---|---|
| [backtest.py](backtest.py) | Input checks, publication cutoffs, feature construction, forecasts and scorecards |
| [policy.py](policy.py) | Validation-only model selection and evaluation on held-out months |
| [Illustrated guide](../../docs/prescription-volume-forecasting.md) | Forecast dates, model explanations and worked examples |
