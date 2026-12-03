"""Builds notebooks/marine_fish_forecasting.ipynb from the cells below.

Run:  python build_notebook.py && jupyter nbconvert --execute --inplace notebooks/marine_fish_forecasting.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Forecasting Sri Lanka's Monthly Marine Fish Production
### Seasonal naive vs SARIMA vs XGBoost vs Prophet

**Data:** Central Bank of Sri Lanka, *Marine Fish Production* (million kg, monthly, Ministry of Fisheries & Aquatic Resource Development).

**Question:** which model gives the most accurate 12-month-ahead forecast of national marine fish production?

Every model is evaluated the same way: fit on history up to a cutoff, then forecast the next 12 months **without seeing any actual values from the forecast window**.
""")

code("""
import warnings; warnings.filterwarnings("ignore")
import logging; logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import xgboost as xgb
from prophet import Prophet

sns.set_theme(style="whitegrid")
FIG = Path("../figures"); FIG.mkdir(exist_ok=True)
RAW = Path("../data/raw/marine_fish_sl_data.csv")
""")

md("""
## 1. Load and clean the raw CBSL export
The export is one wide row with a column per month. Three problems in it are fixed here:

| Issue | Fix |
|---|---|
| Oct–Dec 2023 are entered in thousand kg (`"26,985"`) while every other month is million kg | divide by 1,000 |
| Dec 2024 is empty (not yet published) | dropped, not interpolated |
| **All of 2004 is an exact copy of 2000** (a data-entry error in the source) | 2004 excluded, see below |
""")

code("""
raw = pd.read_csv(RAW, encoding="utf-8-sig")
row = raw[raw["Item Name"].astype(str).str.strip() == "Marine Fish Production"].iloc[0]
month_cols = [c for c in raw.columns if c[:4].isdigit()]

def to_million_kg(v):
    if pd.isna(v) or str(v).strip() == "":
        return np.nan
    s = str(v).strip()
    if "," in s:                       # thousand-kg entries, e.g. "26,985"
        return float(s.replace(",", "")) / 1000
    return float(s)

s = pd.Series([to_million_kg(row[c]) for c in month_cols],
              index=pd.to_datetime(month_cols, format="%Y-%b"), name="production").asfreq("MS")
s = s.dropna()
print(s.index.min().date(), "->", s.index.max().date(), "|", len(s), "months")
""")

code("""
y2000, y2004 = s["2000"].values, s["2004"].values
print("2004 identical to 2000:", np.array_equal(y2000, y2004))
""")

md("""
**Choosing the modelling window.** Besides the duplicated 2004, the series has a structural shock: the
26 Dec 2004 Indian Ocean tsunami destroyed most of the fishing fleet, and production fell to 0.9 M kg in Jan 2005
before recovering through 2005. Neither period reflects normal seasonal behaviour, so models are trained on
**Jan 2006 onwards**, which still gives 17 years of history before the validation year.
""")

code("""
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(s.index, s.values, color="#4C72B0")
ax.axvspan(pd.Timestamp("2004-01-01"), pd.Timestamp("2005-12-01"), color="red", alpha=.12,
           label="Excluded: duplicated 2004 + tsunami recovery")
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-12-01"), color="orange", alpha=.10,
           label="COVID-19 + 2022 fuel crisis")
ax.set(title="Sri Lanka monthly marine fish production", ylabel="Million kg"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "01_series.png", dpi=130); plt.show()

y = s["2006":].copy()
""")

md("## 2. Seasonality and stationarity")
code("""
eda = y.to_frame(); eda["month"] = eda.index.month
fig, ax = plt.subplots(figsize=(11, 4))
sns.boxplot(data=eda, x="month", y="production", color="#8DA0CB", ax=ax)
ax.set(title="Production by calendar month (2006–2024)", xlabel="Month", ylabel="Million kg")
plt.tight_layout(); plt.savefig(FIG / "02_seasonality.png", dpi=130); plt.show()

for name, series in [("level", y), ("seasonal diff (12)", y.diff(12).dropna())]:
    stat, p = adfuller(series)[:2]
    print(f"ADF {name:<20} stat={stat:6.2f}  p={p:.4f}  -> {'stationary' if p < .05 else 'non-stationary'}")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(y.diff(12).dropna(), lags=36, ax=axes[0]); plot_pacf(y.diff(12).dropna(), lags=36, ax=axes[1], method="ywm")
plt.tight_layout(); plt.savefig(FIG / "03_acf_pacf.png", dpi=130); plt.show()
""")

md("""
Strong monthly seasonality: production dips in May–July (south-west monsoon) and peaks around October–March.
The level series is non-stationary; one seasonal difference makes it stationary, so SARIMA uses `D=1, s=12`.

## 3. Evaluation design
* **Validation:** train on 2006–2022, forecast Jan–Dec 2023 → used to choose settings.
* **Test:** retrain on 2006–2023, forecast Jan–Nov 2024 → reported once, untouched until the end.
* Metrics: MAE, RMSE (million kg) and MAPE.
""")

code("""
def metrics(actual, pred):
    return {"MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "MAPE %": mean_absolute_percentage_error(actual, pred) * 100}

splits = {"validation": (y[:"2022"], y["2023"]), "test": (y[:"2023"], y["2024"])}
""")

md("## 4. Models")
code("""
def seasonal_naive(train, h):
    last = train[-12:].values
    return pd.Series(np.resize(last, h), index=pd.date_range(train.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS"))

def sarima(train, h, order=(1, 0, 1), seasonal=(1, 1, 1, 12)):
    res = SARIMAX(train, order=order, seasonal_order=seasonal,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return res.forecast(h)

# small AIC grid on the training data only
best = None
for p in (0, 1, 2):
    for q in (0, 1, 2):
        for P in (0, 1):
            for Q in (0, 1):
                try:
                    aic = SARIMAX(splits["validation"][0], order=(p, 1, q), seasonal_order=(P, 1, Q, 12),
                                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).aic
                except Exception:
                    continue
                if best is None or aic < best[0]:
                    best = (aic, (p, 1, q), (P, 1, Q, 12))
print("Best SARIMA by AIC:", best[1], best[2], f"AIC={best[0]:.1f}")
SARIMA_ORDER, SARIMA_SEASONAL = best[1], best[2]
""")

md("""
**XGBoost without leakage.** Features use only *past* values: lags 1, 2, 3 and 12 and a 3-month rolling mean of lags 1–3,
plus the calendar month. Forecasting is **recursive**: each predicted month is fed back as the lag for the next one, so
the model never sees real values from the forecast year.
""")

code("""
LAGS = (1, 2, 3, 12)

def make_features(series):
    df = pd.DataFrame({"y": series})
    for L in LAGS:
        df[f"lag_{L}"] = series.shift(L)
    df["roll3_past"] = series.shift(1).rolling(3).mean()
    df["month"] = series.index.month
    return df.dropna()

def xgboost_recursive(train, h):
    feats = make_features(train)
    X, t = feats.drop(columns="y"), feats["y"]
    model = xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                             subsample=0.9, colsample_bytree=0.9, random_state=42)
    model.fit(X, t)
    hist = train.copy()
    for _ in range(h):
        nxt = hist.index[-1] + pd.offsets.MonthBegin()
        row = {f"lag_{L}": hist.iloc[-L] for L in LAGS}
        row["roll3_past"] = hist.iloc[-3:].mean()
        row["month"] = nxt.month
        hist.loc[nxt] = float(model.predict(pd.DataFrame([row])[X.columns])[0])
    return hist.iloc[-h:], model

def prophet_fc(train, h):
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
    fut = m.make_future_dataframe(periods=h, freq="MS")
    return m.predict(fut).set_index("ds")["yhat"].iloc[-h:]
""")

code("""
results, forecasts = [], {}
for split, (train, actual) in splits.items():
    h = len(actual)
    fc = {
        "Seasonal naive": seasonal_naive(train, h),
        f"SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL}": sarima(train, h, SARIMA_ORDER, SARIMA_SEASONAL),
        "XGBoost (recursive)": xgboost_recursive(train, h)[0],
        "Prophet": prophet_fc(train, h),
    }
    forecasts[split] = fc
    for name, pred in fc.items():
        results.append({"split": split, "model": name, **metrics(actual.values, pred.values)})

table = pd.DataFrame(results).set_index(["split", "model"]).round(2)
table
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, split in zip(axes, ["validation", "test"]):
    train, actual = splits[split]
    ax.plot(train[-24:].index, train[-24:].values, color="grey", label="history")
    ax.plot(actual.index, actual.values, color="black", lw=2.2, label="actual")
    for name, pred in forecasts[split].items():
        ax.plot(pred.index, pred.values, "--", label=name.split("(")[0].strip())
    ax.set(title=f"{split.title()} forecast ({actual.index[0]:%b %Y}–{actual.index[-1]:%b %Y})", ylabel="Million kg")
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "04_forecasts.png", dpi=130); plt.show()
""")

code("""
test_tbl = table.loc["test"].sort_values("MAPE %")
ax = test_tbl["MAPE %"].plot.barh(figsize=(8, 3), color="#55A868")
ax.invert_yaxis(); ax.set(title="Test MAPE, Jan–Nov 2024 (lower is better)", xlabel="MAPE %", ylabel="")
plt.tight_layout(); plt.savefig(FIG / "05_test_mape.png", dpi=130); plt.show()
table.reset_index().to_csv("../results/metrics.csv", index=False)
test_tbl
""")

md("""
## 5. Conclusions
* See the metrics table above (also saved to `results/metrics.csv`). The README summarises the run that is committed.
* Correcting the leaked feature and comparing models on equal terms (12 months ahead, no peeking) changes the story of the
  original coursework, where XGBoost looked best only because its rolling-mean feature contained the value it was predicting.
* The seasonal naive baseline is hard to beat for this series: any model worth deploying must clear it.

**Limitations:** single national series, no exogenous drivers (fuel prices, monsoon intensity, fleet size), and the 2020–2022
disruptions sit inside the training data.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/marine_fish_forecasting.ipynb")
print("notebook written")
