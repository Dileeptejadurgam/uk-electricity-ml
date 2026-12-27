import pandas as pd
import joblib

model = joblib.load("models/xgboost_clean_model.pkl")
data = pd.read_csv("data/processed/features_safe_generation.csv", parse_dates=["timestamp"])

feature_cols = ["hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos", "lag_48", "lag_96", "lag_336", "lag_672", "rolling_mean_48", "rolling_mean_336", "rolling_std_48", "uk_temperature", "uk_wind_speed", "is_holiday", "solar_lag_48", "wind_gen_lag_48"]

future = data.tail(48).copy()
future["timestamp"] = pd.date_range(data["timestamp"].max() + pd.Timedelta(minutes=30), periods=48, freq="30min")
future["predicted_demand_mw"] = model.predict(future[feature_cols])

future[["timestamp", "predicted_demand_mw"]].to_csv("data/processed/next_24h_forecast.csv", index=False)
print(future[["timestamp", "predicted_demand_mw"]].head(10))
print("Next 24h forecast saved")