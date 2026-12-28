from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_predict():
    response = client.post("/predict", json={
        "hour": 18.5,
        "dayofweek": 2,
        "month": 12,
        "is_weekend": 0,
        "hour_sin": -0.99,
        "hour_cos": -0.13,
        "lag_48": 32000,
        "lag_96": 31500,
        "lag_336": 31000,
        "lag_672": 30500,
        "rolling_mean_48": 28000,
        "rolling_mean_336": 27500,
        "rolling_std_48": 3500,
        "uk_temperature": 5,
        "uk_wind_speed": 10,
        "is_holiday": 0,
    })
    assert response.status_code == 200
    assert response.json()["predicted_demand_mw"] > 0
