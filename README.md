# UK Electricity Demand Forecasting

End-to-end ML project to forecast UK electricity demand using NESO demand data, UK weather data and bank holidays.

## Model
- XGBoost regressor
- Baseline MAPE: 22.51%
- XGBoost MAPE: 6.59%

## Tech Stack
Python, Pandas, XGBoost, FastAPI, Streamlit, Docker

## Run API
docker build -t uk-electricity-ml .
docker run -p 8000:8000 uk-electricity-ml