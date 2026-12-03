# Forecasting Sri Lanka's Monthly Marine Fish Production

Comparing a seasonal-naive baseline, **SARIMA**, **XGBoost** and **Prophet** for 12-month-ahead forecasts of national marine fish production, on equal terms and without data leakage.

![Forecasts](figures/04_forecasts.png)

## Results (test year: Jan–Nov 2024, never seen during model selection)

| Model | MAE (M kg) | RMSE (M kg) | MAPE |
|---|---|---|---|
| **XGBoost (recursive, lag features)** | **1.54** | **1.72** | **6.2%** |
| Seasonal naive (same month last year) | 1.64 | 2.51 | 6.5% |
| SARIMA(2,1,2)(0,1,1)₁₂ | 1.69 | 2.50 | 6.7% |
| Prophet | 5.60 | 5.85 | 22.1% |

XGBoost also led on the 2023 validation year (MAPE 5.2% vs 11.8% for the baseline). On the test year its advantage over the simple seasonal baseline is small in MAPE but clear in RMSE, meaning it avoids the large misses. Prophet's trend component over-reacted to the 2022 dip and under-forecast all of 2024.

## Data

Central Bank of Sri Lanka, *Marine Fish Production* (million kg, monthly, 2000–2024; source: Ministry of Fisheries & Aquatic Resource Development). Raw export in [`data/raw/`](data/raw).

Data-quality issues found and handled in the notebook:

| Issue | Handling |
|---|---|
| All 12 months of **2004 are an exact copy of 2000** in the source | excluded |
| Dec 2004 tsunami: production collapsed to 0.9 M kg in Jan 2005 | training starts Jan 2006 |
| Oct–Dec 2023 entered in thousand kg (`"26,985"`) | converted to million kg |
| Dec 2024 not yet published | dropped (not interpolated) |

## Method

1. **Seasonality and stationarity:** clear monsoon seasonality (a dip in May–July). ADF test: level non-stationary, stationary after one seasonal difference.
2. **Evaluation design:** train 2006–2022, validate on 2023; retrain through 2023, test on Jan–Nov 2024. Every model forecasts the whole horizon from its cutoff, with no access to actuals inside the forecast window.
3. **SARIMA:** order picked by AIC grid search on training data only.
4. **XGBoost:** lags 1, 2, 3 and 12, a rolling mean of *past* months, and calendar month. Forecasts are made **recursively**: each prediction becomes the lag input for the next month.
5. **Prophet:** yearly seasonality on monthly data.

### What changed from the original coursework version
- The original 3-month rolling-mean feature included the month being predicted (**target leakage**), which made XGBoost look better than it was.
- XGBoost was originally scored one step ahead with real lag values, while SARIMA and Prophet forecast 12 months blind. All models now use the same 12-step setup.
- Added the seasonal-naive baseline, the source-data fixes above, and a held-out test year.

## Run it

```bash
pip install -r requirements.txt
python build_notebook.py
cd notebooks && jupyter nbconvert --to notebook --execute --inplace marine_fish_forecasting.ipynb
```

Metrics are written to [`results/metrics.csv`](results/metrics.csv) and charts to [`figures/`](figures).

## Limitations
A single national series with no external drivers (fuel prices, monsoon strength, fleet size). The 2020–2022 COVID and fuel-crisis disruptions sit inside the training data.

---
*Originally my HND in Data Science final project; revised and corrected for this portfolio.*
