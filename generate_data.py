"""Creates a realistic monthly sales dataset (with deliberate messiness) so the project runs offline.
Replace data/historical_sales.csv with any real dataset (columns: date, sales) and the pipeline still works."""
import numpy as np, pandas as pd, os
rng = np.random.default_rng(42)
dates = pd.date_range("2019-01-01", "2026-11-01", freq="MS")
t = np.arange(len(dates))
trend = 20000 + 260 * t
season = 4500 * np.sin(2 * np.pi * (dates.month - 3) / 12) + 2000 * (dates.month == 12)
noise = rng.normal(0, 1300, len(t))
sales = trend + season + noise
df = pd.DataFrame({"date": dates, "sales": sales.round(2)})
# inject real-world dirt: missing values, an outlier, a duplicate row
df.loc[[11, 40, 63], "sales"] = np.nan
df.loc[28, "sales"] *= 2.6
df = pd.concat([df, df.iloc[[50]]]).sort_values("date")
os.makedirs("data", exist_ok=True)
df.to_csv("data/historical_sales.csv", index=False)
print(df.shape)
