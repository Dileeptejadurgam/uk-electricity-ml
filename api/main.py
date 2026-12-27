from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="UK Electricity Demand Forecasting API")
model = joblib.load("models/xgboost_final_model.pkl")

class PredictionInput(BaseModel):
    hour: float
    dayofweek: int
    month: int
    is_weekend: int
    hour_sin: float
    hour_cos: float
    lag_48: float
    lag_336: float
    rolling_mean_48: float
    uk_temperature: float
    uk_wind_speed: float
    is_holiday: int

@app.get("/")
def home():
    return {"message": "UK Electricity Demand Forecasting API is running"}

@app.post("/predict")
def predict(data: PredictionInput):
    features = pd.DataFrame([data.model_dump()])
    prediction = model.predict(features)[0]
    return {"predicted_demand_mw": round(float(prediction), 2)}