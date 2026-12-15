# Forecasting Flu Season in Illinois with Weather and Traffic Data

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![R](https://img.shields.io/badge/R-fable_%7C_tsibble-276DC3?logo=r&logoColor=white)
![N-HiTS](https://img.shields.io/badge/N--HiTS-NeuralForecast-EE4C2C?logo=pytorch&logoColor=white)
![Random Forest](https://img.shields.io/badge/Random_Forest-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2)
![Google Colab](https://img.shields.io/badge/Colab-GPU-F9AB00?logo=googlecolab&logoColor=white)

Can we predict **when flu season will hit Illinois and how bad it will be**? This project
forecasts weekly positive influenza tests in Illinois (CDC, 2015 to present) using
historical flu counts together with **Chicago weather** (NOAA) and **traffic congestion**
(City of Chicago) as signals for cold weather and travel. We compare a statistical
SARIMAX model, a Random Forest with engineered lag features, and the **N-HiTS** deep
learning forecaster. The goal is to help healthcare systems decide when to promote flu
shots and when to staff up.

> UChicago MS in Applied Data Science · Time Series Analysis & Forecasting final project
> · Team **ThymeSeries**: Janvi, Tori, and Nick

![N-HiTS forecast vs actual flu cases](figures/nhits_test_forecast.png)

## Highlights

- **N-HiTS with weather and traffic was the most accurate model:** test RMSE **62.72**
  vs **87.98** for SARIMAX, a **29% reduction**
- **Weather and travel data help:** adding them to N-HiTS cut RMSE by **17%**
  (75.57 → 62.72) and MAE by **15%** (42.32 → 35.90) compared with flu history alone
- **Quantified COVID's impact:** the SARIMAX intervention term shows flu cases ran
  about **67% lower** during the pandemic (March 2020 – May 2021)
- **No data leakage:** the test period (Sept 2024 – Jan 2026) uses only information
  available at forecast time; exogenous inputs come from seasonal averages built on
  training data only

## Results

Test period: Sept 1, 2024 – Jan 12, 2026 (weekly). Lower is better.

| Model | RMSE | MAE | Takeaway |
|---|---|---|---|
| SARIMAX: ARIMA(2,0,0)(1,1,0)[52] + temperature + COVID dummy | 87.98 | 50.76 | Captures seasonality well and makes the effects interpretable, but has wide prediction intervals |
| Random Forest (lag, momentum, and seasonal features, tuned) | 74.79 | 39.37 | Predicts the relative size and timing of spikes; SHAP shows recent case counts dominate |
| N-HiTS baseline (flu history only) | 75.57 | 42.32 | Learns yearly seasonality from a 52-week input window |
| **N-HiTS + weather, traffic, COVID** | **62.72** | **35.90** | **Best overall**; exogenous signals add real predictive value |

The N-HiTS model forecasts flu cases falling by about 50% over the 8 weeks after
January 12, 2026, which points to lower short-term staffing needs.

<p>
  <img src="figures/flu_temp_traffic_normalized.png" width="49%" alt="Flu cases, temperature, and traffic speed over time">
  <img src="figures/random_forest_shap.png" width="35%" alt="Random Forest SHAP feature importance">
</p>

## Approach

1. **Data pipeline:** aligned three sources with different frequencies to a common
   weekly (Monday) index, filled gaps, and z-scored temperature and traffic so models
   learn deviations rather than levels (this limits spurious correlation)
2. **EDA:** strong but imperfect yearly seasonality, no long-term trend, no 2020–21 flu
   season, and negative relationships between flu and temperature and between flu and
   traffic speed
3. **SARIMAX (R, `fable`):** seasonal ARIMA on log(cases + 1) with lagged temperature
   z-score and a COVID intervention dummy
4. **Random Forest (Python):** lags picked from ACF, PACF, and CCF plots, plus momentum,
   velocity, and sin/cos week-of-year features; hyperparameters tuned with time-series
   cross-validation; SHAP for explainability
5. **N-HiTS (NeuralForecast, Colab GPU):** 52-week input window, trained Sept 2015 –
   Sept 2024, with and without exogenous variables, plus an 8-week forward forecast

## Data

All sources are public.

| Data | Source | File |
|---|---|---|
| Weekly positive flu tests (type A + B), Illinois | CDC FluView (NREVSS clinical labs) | `data/il_NREVSS_Clinical_Labs.csv` |
| Daily temperature, precipitation, snow | NOAA NCEI, Chicago station | `data/weather_data_raw.csv` |
| Weekly traffic speed (congestion proxy) | City of Chicago data portal | `data/chicago_congestion_by_week.csv` |
| Merged weekly modeling dataset | Output of notebook 01 | `data/flu_weather_traffic_weekly.csv` |

## Repository structure

```
data/                              raw and merged weekly datasets
notebooks/
  01_data_cleaning_and_eda.ipynb   merge, clean, and explore the three sources
  02_sarimax.Rmd                   SARIMAX models in R (02_sarimax.html is the rendered report)
  03_random_forest.ipynb           feature engineering, tuning, SHAP
  04_nhits_baseline.ipynb          N-HiTS on flu history only
  05_nhits_with_exogenous.ipynb    N-HiTS with weather, traffic, and COVID
figures/                           charts used in this README
```

## How to run

The notebooks read CSVs from the working directory, so copy the files in `data/` next
to the notebook (or run from `data/`). The N-HiTS notebooks were built for Google
Colab and use its file-upload prompt; a GPU runtime is recommended.

```bash
pip install -r requirements.txt
```

For the R analysis, install `readr`, `dplyr`, `tsibble`, `fable`, `feasts`, `zoo`,
`tseries`, `KFAS`, and `ggplot2`, then knit `notebooks/02_sarimax.Rmd`.
