import requests
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from xgboost import XGBRegressor

# 1. Download latest NESO data
url = "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/8a4a771c-3929-4e56-93ad-cdf13219dea5/download/demanddataupdate_2026.csv"
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/raw/demanddataupdate_2026.csv").write_bytes(requests.get(url, timeout=60).content)
print("Latest NESO data downloaded")

# 2. Load existing feature data
data = pd.read_csv("data/processed/features_safe_generation.csv", parse_dates=["timestamp"])
feature_cols = ["hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos", "lag_48", "lag_96", "lag_336", "lag_672", "rolling_mean_48", "rolling_mean_336", "rolling_std_48", "uk_temperature", "uk_wind_speed", "is_holiday", "solar_lag_48", "wind_gen_lag_48"]

# 3. Train clean model
anomaly_dates = pd.date_range("2026-12-04", "2026-12-09").date
train = data[~data["timestamp"].dt.date.isin(anomaly_dates)]
model = XGBRegressor(n_estimators=800, learning_rate=0.02, max_depth=4, subsample=0.9, colsample_bytree=0.9, random_state=42)
model.fit(train[feature_cols], train["ND"])
joblib.dump(model, "models/xgboost_clean_model.pkl")
print("Model retrained")

# 4. Forecast next 24 hours
future = data.tail(48).copy()
future["timestamp"] = pd.date_range(data["timestamp"].max() + pd.Timedelta(minutes=30), periods=48, freq="30min")
future["predicted_demand_mw"] = model.predict(future[feature_cols])
future[["timestamp", "predicted_demand_mw"]].to_csv("data/processed/next_24h_forecast.csv", index=False)
print(future[["timestamp", "predicted_demand_mw"]].head())
print("Pipeline complete")