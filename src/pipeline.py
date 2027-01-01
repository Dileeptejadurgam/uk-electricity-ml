import json
import joblib
import numpy as np
import pandas as pd
import requests
from pathlib import Path
from xgboost import XGBRegressor

FEATURE_COLS = [
    "hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos",
    "lag_48", "lag_96", "lag_336", "lag_672",
    "rolling_mean_48", "rolling_mean_336", "rolling_std_48",
    "uk_temperature", "uk_wind_speed", "is_holiday",
]

CITIES = [
    (51.5074, -0.1278),   # London
    (52.4862, -1.8904),   # Birmingham
    (53.4808, -2.2426),   # Manchester
    (53.8008, -1.5491),   # Leeds
    (55.8642, -4.2518),   # Glasgow
    (51.4816, -3.1791),   # Cardiff
]


def get_json(url, params=None):
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def download_neso():
    """Download 2024, 2025 and the current-year NESO demand files."""
    package = get_json(
        "https://api.neso.energy/api/3/action/datapackage_show",
        {"id": "historic-demand-data"},
    )
    resources = {
        item["name"]: item["path"]
        for item in package["result"]["resources"]
        if item.get("path", "").endswith(".csv")
    }

    frames = []
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    current_year = pd.Timestamp.now().year
    # NESO may not publish the new year's file immediately in January.
    # Use the latest three available years instead of assuming the
    # current-year file already exists.
    available_years = sorted(
        int(name.rsplit("_", 1)[-1])
        for name in resources
        if name.startswith("historic_demand_data_")
        and name.rsplit("_", 1)[-1].isdigit()
    )
    years = [year for year in available_years if year <= current_year][-3:]
    for year in years:
        name = f"historic_demand_data_{year}"
        print(f"Downloading NESO {year}...")
        frame = pd.read_csv(resources[name])
        frame.to_csv(f"data/raw/demanddata_{year}.csv", index=False)
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = (
        pd.to_datetime(data["SETTLEMENT_DATE"], format="mixed", dayfirst=True)
        + pd.to_timedelta((data["SETTLEMENT_PERIOD"] - 1) * 30, unit="minutes")
    )
    data = data[["timestamp", "ND"]]
    data = data.drop_duplicates("timestamp").sort_values("timestamp")
    return append_recent_elexon(data)


def append_recent_elexon(data):
    """Append recent Elexon INDO demand after the delayed NESO file."""
    start = data["timestamp"].max().normalize() + pd.Timedelta(days=1)
    end = pd.Timestamp.now().normalize()
    if start > end:
        recent = pd.DataFrame(columns=["timestamp", "ND"])
    else:
        response = requests.get(
            "https://data.elexon.co.uk/bmrs/api/v1/demand/outturn",
            params={
                "settlementDateFrom": str(start.date()),
                "settlementDateTo": str(end.date()),
                "format": "json",
            },
            timeout=60,
        )
        response.raise_for_status()
        rows = response.json()["data"]
        recent = pd.DataFrame({
            "timestamp": pd.to_datetime(
                [row["startTime"] for row in rows]
            ).tz_localize(None),
            "ND": [row["initialDemandOutturn"] for row in rows],
        })
    combined = pd.concat([data, recent], ignore_index=True)
    combined = combined.drop_duplicates("timestamp", keep="first")
    combined = combined.sort_values("timestamp").set_index("timestamp")
    combined = combined.asfreq("30min")
    # Forward-fill only: never use a future value to fill the past.
    combined["ND"] = combined["ND"].ffill()
    return combined.reset_index()


def bank_holidays():
    data = get_json("https://www.gov.uk/bank-holidays.json")
    return {
        pd.Timestamp(event["date"]).date()
        for region in ("england-and-wales", "scotland")
        for event in data[region]["events"]
    }


def weather(start_date, end_date, forecast=False):
    """Average hourly weather from six UK cities."""
    endpoint = (
        "https://api.open-meteo.com/v1/forecast"
        if forecast
        else "https://archive-api.open-meteo.com/v1/archive"
    )
    city_frames = []
    for latitude, longitude in CITIES:
        data = get_json(endpoint, {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": str(start_date),
            "end_date": str(end_date),
            "hourly": "temperature_2m,wind_speed_10m",
            "timezone": "Europe/London",
        })
        city_frames.append(pd.DataFrame({
            "timestamp": pd.to_datetime(data["hourly"]["time"]),
            "uk_temperature": data["hourly"]["temperature_2m"],
            "uk_wind_speed": data["hourly"]["wind_speed_10m"],
        }))
    return (
        pd.concat(city_frames)
        .groupby("timestamp", as_index=False)
        .mean(numeric_only=True)
        .sort_values("timestamp")
    )


def add_calendar(frame, holidays):
    frame = frame.copy()
    frame["hour"] = frame["timestamp"].dt.hour + frame["timestamp"].dt.minute / 60
    frame["dayofweek"] = frame["timestamp"].dt.day_of_week
    frame["month"] = frame["timestamp"].dt.month
    frame["is_weekend"] = (frame["dayofweek"] >= 5).astype(int)
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
    frame["is_holiday"] = frame["timestamp"].dt.date.isin(holidays).astype(int)
    return frame


def build_training_features(demand, holidays):
    data = demand.copy()
    data["lag_48"] = data["ND"].shift(48)
    data["lag_96"] = data["ND"].shift(96)
    data["lag_336"] = data["ND"].shift(336)
    data["lag_672"] = data["ND"].shift(672)
    shifted = data["ND"].shift(48)
    data["rolling_mean_48"] = shifted.rolling(48).mean()
    data["rolling_mean_336"] = shifted.rolling(336).mean()
    data["rolling_std_48"] = shifted.rolling(48).std()

    print("Downloading historical UK weather...")
    historical_weather = weather(
        data["timestamp"].min().date(),
        data["timestamp"].max().date(),
        forecast=False,
    )
    data = pd.merge_asof(
        data.sort_values("timestamp"),
        historical_weather,
        on="timestamp",
        direction="backward",
    )
    data = add_calendar(data, holidays)
    return data.dropna(subset=FEATURE_COLS + ["ND"]).reset_index(drop=True)


def build_future_features(demand, holidays):
    latest = demand["timestamp"].max()
    future = pd.DataFrame({
        "timestamp": pd.date_range(
            latest + pd.Timedelta(minutes=30), periods=48, freq="30min"
        )
    })

    indexed = demand.set_index("timestamp")
    for lag in (48, 96, 336, 672):
        future[f"lag_{lag}"] = [
            indexed["ND"].get(timestamp - pd.Timedelta(minutes=30 * lag))
            for timestamp in future["timestamp"]
        ]

    # Same definition as training: rolling values end 48 half-hours
    # before the target, so no future demand is used.
    extended_index = pd.date_range(
        indexed.index.min(), future["timestamp"].max(), freq="30min"
    )
    shifted = indexed["ND"].reindex(extended_index).shift(48)
    rolling = pd.DataFrame({
        "rolling_mean_48": shifted.rolling(48).mean(),
        "rolling_mean_336": shifted.rolling(336).mean(),
        "rolling_std_48": shifted.rolling(48).std(),
    })
    future = future.join(rolling, on="timestamp")

    print("Downloading forecast UK weather...")
    future_weather = weather(
        future["timestamp"].min().date(),
        future["timestamp"].max().date(),
        forecast=True,
    )
    future = pd.merge_asof(
        future.sort_values("timestamp"),
        future_weather,
        on="timestamp",
        direction="backward",
    )
    future = add_calendar(future, holidays)
    if future[FEATURE_COLS].isna().any().any():
        raise ValueError("Future features contain missing values")
    return future


def carbon_intensity(start, end):
    """Fetch carbon intensity for the forecast window and dashboard."""
    start_text = start.strftime("%Y-%m-%dT%H:%MZ")
    end_text = end.strftime("%Y-%m-%dT%H:%MZ")
    data = get_json(
        f"https://api.carbonintensity.org.uk/intensity/{start_text}/{end_text}"
    )
    rows = []
    for item in data["data"]:
        rows.append({
            "timestamp": pd.to_datetime(item["from"]).tz_localize(None),
            "carbon_intensity": (
                item["intensity"].get("actual")
                if item["intensity"].get("actual") is not None
                else item["intensity"].get("forecast")
            ),
        })
    return pd.DataFrame(rows).sort_values("timestamp")


def main():
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)

    holidays = bank_holidays()
    demand = download_neso()
    print("Latest NESO timestamp:", demand["timestamp"].max())

    training = build_training_features(demand, holidays)
    training.to_csv(
        "data/processed/features_safe_generation.csv", index=False
    )

    anomaly_dates = pd.date_range("2026-12-04", "2026-12-09").date
    clean = training[
        ~training["timestamp"].dt.date.isin(anomaly_dates)
    ]
    test_start = clean["timestamp"].max() - pd.Timedelta(days=30)
    eval_train = clean[clean["timestamp"] <= test_start]
    test = clean[clean["timestamp"] > test_start]
    params_path = Path("models/best_params.json")
    params = (
        json.loads(params_path.read_text())
        if params_path.exists()
        else {
            "n_estimators": 800, "learning_rate": 0.02,
            "max_depth": 4, "subsample": 0.9,
            "colsample_bytree": 0.9, "random_state": 42,
        }
    )
    eval_model = XGBRegressor(**params)
    eval_model.fit(eval_train[FEATURE_COLS], eval_train["ND"])
    predictions = eval_model.predict(test[FEATURE_COLS])
    mape = float(np.mean(np.abs(
        (test["ND"] - predictions) / test["ND"]
    )) * 100)
    baseline_mape = float(np.mean(np.abs(
        (test["ND"] - test["lag_336"]) / test["ND"]
    )) * 100)
    Path("data/processed/metrics.json").write_text(json.dumps({
        "baseline_mape": round(baseline_mape, 2),
        "xgboost_mape": round(mape, 2),
        "test_start": str(test["timestamp"].min()),
        "test_end": str(test["timestamp"].max()),
    }, indent=2))
    print(f"Last-30-days MAPE: {mape:.2f}%")

    train = clean
    model = XGBRegressor(**params)
    model.fit(train[FEATURE_COLS], train["ND"])
    joblib.dump(model, "models/xgboost_clean_model.pkl")
    print("Model retrained on rebuilt features")

    future = build_future_features(demand, holidays)
    future["predicted_demand_mw"] = model.predict(future[FEATURE_COLS])

    carbon = carbon_intensity(
        future["timestamp"].min(),
        future["timestamp"].max() + pd.Timedelta(minutes=30),
    )
    carbon.to_csv("data/processed/carbon_intensity.csv", index=False)
    forecast = pd.merge_asof(
        future[["timestamp", "predicted_demand_mw"]].sort_values("timestamp"),
        carbon,
        on="timestamp",
        direction="backward",
    )
    forecast.to_csv(
        "data/processed/next_24h_forecast.csv", index=False
    )
    print(forecast.head(10).to_string(index=False))
    print("Automatic pipeline complete")

if __name__ == "__main__":
    main()
