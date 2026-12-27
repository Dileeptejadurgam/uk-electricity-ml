from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200

def test_predict():
    payload = {
        "hour": 18.5,
        "dayofweek": 2,
        "month": 12,
        "is_weekend": 0,
        "hour_sin": -0.991,
        "hour_cos": -0.131,
        "lag_48": 32000,
        "lag_336": 31000,
        "rolling_mean_48": 28000,
        "uk_temperature": 5,
        "uk_wind_speed": 10,
        "is_holiday": 0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_demand_mw"] > 0