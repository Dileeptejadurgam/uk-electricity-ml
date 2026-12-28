import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from pipeline import (
    FEATURE_COLS,
    bank_holidays,
    build_training_features,
    download_neso,
)

DEFAULT_PARAMS = {
    "n_estimators": 800,
    "learning_rate": 0.02,
    "max_depth": 4,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": 42,
}


def mape(actual, predicted):
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100)


def main():
    holidays = bank_holidays()
    demand = download_neso()
    data = build_training_features(demand, holidays)

    anomaly_dates = pd.date_range("2026-12-04", "2026-12-09").date
    data = data[~data["timestamp"].dt.date.isin(anomaly_dates)]

    # Monthly tuning uses only the latest 30 days as validation.
    # The daily pipeline's final test reporting remains separate.
    validation_start = data["timestamp"].max() - pd.Timedelta(days=30)
    train = data[data["timestamp"] <= validation_start]
    validation = data[data["timestamp"] > validation_start]

    candidates = []
    for max_depth, learning_rate, n_estimators in itertools.product(
        [3, 4, 5],
        [0.02, 0.03],
        [600, 800],
    ):
        params = {
            **DEFAULT_PARAMS,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
        }
        model = XGBRegressor(**params)
        model.fit(train[FEATURE_COLS], train["ND"])
        score = mape(
            validation["ND"],
            model.predict(validation[FEATURE_COLS]),
        )
        candidates.append((score, params))
        print(f"Validation MAPE {score:.2f}% | {params}")

    candidates.sort(key=lambda item: item[0])
    best_score, best_params = candidates[0]

    current_model = XGBRegressor(**DEFAULT_PARAMS)
    current_model.fit(train[FEATURE_COLS], train["ND"])
    current_score = mape(
        validation["ND"],
        current_model.predict(validation[FEATURE_COLS]),
    )

    # Replace parameters only for a clear improvement. This reduces
    # unstable month-to-month changes from tiny validation differences.
    chosen_params = (
        best_params
        if best_score < current_score - 0.10
        else DEFAULT_PARAMS
    )
    chosen_score = min(best_score, current_score)

    Path("models").mkdir(parents=True, exist_ok=True)
    Path("models/best_params.json").write_text(
        json.dumps(chosen_params, indent=2)
    )
    Path("data/processed/tuning_metrics.json").write_text(json.dumps({
        "validation_start": str(validation["timestamp"].min()),
        "validation_end": str(validation["timestamp"].max()),
        "current_mape": round(current_score, 2),
        "best_candidate_mape": round(best_score, 2),
        "chosen_mape": round(chosen_score, 2),
        "chosen_params": chosen_params,
    }, indent=2))
    print("Monthly tuning complete")
    print("Chosen parameters:", chosen_params)


if __name__ == "__main__":
    main()
