"""
Predictive Analytics Using Historical Data
Pipeline: load -> clean/preprocess -> feature engineering -> train models -> evaluate -> visualise -> forecast
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA, OUT = "data/historical_sales.csv", "outputs/"
TEST_MONTHS, HORIZON, LAGS = 12, 12, [1, 2, 3, 6, 12]

# ------------------------------------------------------------------ 1. LOAD
raw = pd.read_csv(DATA, parse_dates=["date"])
print("Raw shape:", raw.shape)
print("Missing values:\n", raw.isna().sum(), "\nDuplicate rows:", raw.duplicated().sum())

# ------------------------------------------------------------------ 2. CLEAN
df = raw.drop_duplicates().sort_values("date").set_index("date").asfreq("MS")
# outliers: flag points far from a rolling median (robust to trend), then treat as missing
roll_med = df["sales"].rolling(7, center=True, min_periods=3).median()
resid = df["sales"] - roll_med
mad = (resid - resid.median()).abs().median()
outliers = resid.abs() > 6 * 1.4826 * mad
print("Outliers detected:", df.index[outliers].strftime("%Y-%m").tolist())
df.loc[outliers, "sales"] = np.nan
n_missing = int(df["sales"].isna().sum())
df["sales"] = df["sales"].interpolate(method="linear")      # fill gaps
print(f"Filled {n_missing} missing/outlier values by interpolation. Clean rows: {len(df)}")

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(raw.drop_duplicates().set_index("date")["sales"], alpha=.5, label="Raw", color="tab:red")
ax.plot(df["sales"], label="Cleaned", color="tab:blue")
ax.set_title("Before vs After Cleaning"); ax.legend(); fig.tight_layout()
fig.savefig(OUT + "01_cleaning.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ 3. EDA
dec = df["sales"].rolling(12, center=True).mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(df["sales"], label="Monthly sales"); axes[0].plot(dec, color="black", label="12-mo trend")
axes[0].set_title("Trend"); axes[0].legend()
df.groupby(df.index.month)["sales"].mean().plot.bar(ax=axes[1], color="tab:green")
axes[1].set_title("Average sales by calendar month (seasonality)"); axes[1].set_xlabel("Month")
fig.tight_layout(); fig.savefig(OUT + "02_eda.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ 4. FEATURES
def time_features(idx):
    f = pd.DataFrame(index=idx)
    f["t"] = (idx.year - 2019) * 12 + idx.month
    m = pd.get_dummies(idx.month, prefix="m").astype(float); m.index = idx
    for k in range(1, 13):
        if f"m_{k}" not in m: m[f"m_{k}"] = 0.0
    return pd.concat([f, m[[f"m_{k}" for k in range(2, 13)]]], axis=1)

def lag_features(series):
    f = pd.DataFrame(index=series.index)
    for l in LAGS: f[f"lag_{l}"] = series.shift(l)
    f["roll_mean_3"] = series.shift(1).rolling(3).mean()
    f["roll_mean_12"] = series.shift(1).rolling(12).mean()
    f["month"] = series.index.month
    f["t"] = (series.index.year - 2019) * 12 + series.index.month
    return f

y = df["sales"]
train_y, test_y = y.iloc[:-TEST_MONTHS], y.iloc[-TEST_MONTHS:]

# ------------------------------------------------------------------ 5. MODELS
results, preds = {}, {}

# baseline: seasonal naive (same month last year)
preds["Seasonal Naive (baseline)"] = y.shift(12).loc[test_y.index]

# (a) Linear regression: trend + month dummies
Xt = time_features(y.index)
lr = LinearRegression().fit(Xt.loc[train_y.index], train_y)
preds["Linear Regression"] = pd.Series(lr.predict(Xt.loc[test_y.index]), test_y.index)

# (b,c) tree ensembles on lag features (rows with NaN lags dropped)
Xl = lag_features(y)
valid = Xl.dropna().index
tr_idx = valid.intersection(train_y.index)
rf = RandomForestRegressor(n_estimators=400, random_state=42).fit(Xl.loc[tr_idx], y.loc[tr_idx])
gb = GradientBoostingRegressor(n_estimators=300, learning_rate=.05, max_depth=3, random_state=42).fit(Xl.loc[tr_idx], y.loc[tr_idx])

def recursive_forecast(model, history, future_idx):
    """Predict step by step, feeding each prediction back in as a lag (no peeking at test data)."""
    hist = history.copy()
    out = []
    for d in future_idx:
        hist.loc[d] = np.nan
        row = lag_features(hist).loc[[d]]
        p = model.predict(row)[0]
        hist.loc[d] = p; out.append(p)
    return pd.Series(out, future_idx)

preds["Random Forest"] = recursive_forecast(rf, train_y, test_y.index)
preds["Gradient Boosting"] = recursive_forecast(gb, train_y, test_y.index)

# ------------------------------------------------------------------ 6. EVALUATE
for name, p in preds.items():
    results[name] = {
        "MAE": mean_absolute_error(test_y, p),
        "RMSE": mean_squared_error(test_y, p) ** .5,
        "MAPE %": (abs((test_y - p) / test_y).mean()) * 100,
        "R2": r2_score(test_y, p),
    }
res = pd.DataFrame(results).T.round(3).sort_values("RMSE")
print("\nModel comparison on last", TEST_MONTHS, "months (hold-out):\n", res)
res.to_csv(OUT + "model_metrics.csv")
best = res.drop(index="Seasonal Naive (baseline)").index[0]
print("Best model:", best)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(y.iloc[-36:], label="Actual", color="black", lw=2)
for n, p in preds.items(): ax.plot(p, "--", label=f"{n} (RMSE {res.loc[n,'RMSE']:.0f})")
ax.axvline(test_y.index[0], color="grey", ls=":"); ax.set_title("Hold-out predictions vs actual")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT + "03_model_comparison.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3.8))
err = test_y - preds[best]; ax.bar(err.index, err, width=20, color="tab:orange")
ax.axhline(0, color="black"); ax.set_title(f"Residuals – {best}"); fig.tight_layout()
fig.savefig(OUT + "04_residuals.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ 7. FORECAST NEXT 12 MONTHS
future_idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=HORIZON, freq="MS")
if best == "Linear Regression":
    final = LinearRegression().fit(Xt, y)
    fc = pd.Series(final.predict(time_features(y.index.append(future_idx)).loc[future_idx]), future_idx)
else:
    cls = RandomForestRegressor if best == "Random Forest" else GradientBoostingRegressor
    kw = dict(n_estimators=400, random_state=42) if best == "Random Forest" else dict(n_estimators=300, learning_rate=.05, max_depth=3, random_state=42)
    v = Xl.dropna().index
    final = cls(**kw).fit(Xl.loc[v], y.loc[v])
    fc = recursive_forecast(final, y, future_idx)
# simple prediction band from hold-out residual spread
band = 1.96 * (test_y - preds[best]).std()
pd.DataFrame({"forecast": fc.round(2), "lower": (fc - band).round(2), "upper": (fc + band).round(2)}).to_csv(OUT + "forecast_next_12_months.csv")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(y, label="Historical", color="tab:blue")
ax.plot(fc, label=f"Forecast ({best})", color="tab:red", lw=2)
ax.fill_between(fc.index, fc - band, fc + band, color="tab:red", alpha=.15, label="~95% band")
ax.set_title("Sales forecast – next 12 months"); ax.legend(); fig.tight_layout()
fig.savefig(OUT + "05_forecast.png", dpi=130); plt.close(fig)
print("\nForecast saved. Next 12 months:\n", fc.round(0))
