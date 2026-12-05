# Predictive Analytics Using Historical Data
> **Note:** The dataset in this repository is synthetic sample data created for demonstration purposes. The pipeline works with any real dataset in the same format (`date` and `sales` columns).

**Author:** Jayaveanthan V M | Thiranex Internship, Task 3
Forecasts future monthly sales from historical data using regression and machine-learning models.

## Pipeline
1. **Load** historical data (`data/historical_sales.csv`, columns `date`, `sales`)
2. **Clean / preprocess** – remove duplicates, enforce monthly frequency, detect outliers (rolling-median + MAD), interpolate missing values
3. **Explore** – trend and seasonality plots
4. **Feature engineering** – time index, month dummies, lag features (1,2,3,6,12), rolling means
5. **Models** – Seasonal Naive (baseline), Linear Regression (trend + seasonality), Random Forest, Gradient Boosting
6. **Evaluate** – time-ordered hold-out (last 12 months) using MAE, RMSE, MAPE, R²
7. **Visualise & forecast** – next 12 months with a ~95% prediction band

## Results (hold-out, last 12 months)
| Model | MAE | RMSE | MAPE % | R² |
|---|---|---|---|---|
| Linear Regression | 799.5 | 973.3 | 1.93 | 0.936 |
| Gradient Boosting | 1741.8 | 2132.5 | 3.93 | 0.695 |
| Random Forest | 1748.3 | 2214.6 | 3.94 | 0.671 |
| Seasonal Naive (baseline) | 3011.6 | 3131.1 | 7.02 | 0.342 |

Linear Regression wins because the data has a clear linear trend plus stable seasonality; tree models cannot extrapolate a rising trend beyond the range seen in training.

## Run
```
pip install -r requirements.txt
python generate_data.py      # optional: creates the sample dataset
python predictive_model.py   # runs everything, saves charts/metrics to outputs/
```
To use your own data, replace `data/historical_sales.csv` (keep `date` and `sales` columns).

## Outputs
`outputs/` contains cleaning, EDA, model-comparison, residual and forecast charts plus `model_metrics.csv` and `forecast_next_12_months.csv`.
