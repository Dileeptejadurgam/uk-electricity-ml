# UK Electricity Demand Forecasting

End-to-end ML project forecasting UK electricity demand using NESO data, weather data, XGBoost, FastAPI, Streamlit and Docker.

## Problem
Predict UK electricity demand for the next 24 hours and identify the cleanest electricity time using carbon intensity data.

## Data
- NESO Historic Demand Data 2024-2026
- Open-Meteo weather data for 6 UK cities
- UK bank holidays
- Carbon Intensity API

## Approach
- Cleaned mixed date formats, duplicates and missing half-hours
- Created calendar, lag, rolling, weather, holiday and generation features
- Used time-based train/validation/test split
- Checked and removed data leakage
- Excluded Dec 4-9 2026 anomaly block with implausible demand/solar values
- Trained XGBoost and compared LightGBM and ensemble

## Results
- Baseline MAPE: 22.51%
- Clean leakage-safe XGBoost MAPE: 5.77%

## Tech Stack
Python, Pandas, XGBoost, FastAPI, Streamlit, Docker, GitHub Actions

## Run API
```powershell
docker build -t uk-electricity-ml .
docker run -p 8000:8000 uk-electricity-ml