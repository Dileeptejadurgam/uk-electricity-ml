from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="UK Electricity Demand Forecasting API")
model = joblib.load("models/xgboost_clean_model.pkl")

FEATURE_COLS = [
    "hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos",
    "lag_48", "lag_96", "lag_336", "lag_672",
    "rolling_mean_48", "rolling_mean_336", "rolling_std_48",
    "uk_temperature", "uk_wind_speed", "is_holiday",
]


class PredictionInput(BaseModel):
    hour: float
    dayofweek: int
    month: int
    is_weekend: int
    hour_sin: float
    hour_cos: float
    lag_48: float
    lag_96: float
    lag_336: float
    lag_672: float
    rolling_mean_48: float
    rolling_mean_336: float
    rolling_std_48: float
    uk_temperature: float
    uk_wind_speed: float
    is_holiday: int


@app.get("/")
def home():
    return {"message": "UK Electricity Demand Forecasting API is running"}


@app.post("/predict")
def predict(data: PredictionInput):
    features = pd.DataFrame([data.model_dump()])[FEATURE_COLS]
    prediction = model.predict(features)[0]
    return {"predicted_demand_mw": round(float(prediction), 2)}
