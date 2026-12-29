"""Compare XGBoost avec et sans météo, sur les jeux household et appliances.

Lancement : python -m src.models.weather_compare
"""
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data.loader import load_dataset, get_target
from src.data.weather import load_weather

# Colonnes météo déjà présentes dans appliances
APPLIANCES_WEATHER = ["t_out_lag_1", "press_mm_hg_lag_1", "rh_out_lag_1",
                      "windspeed_lag_1", "visibility_lag_1", "tdewpoint_lag_1"]


def household_splits():
    """Ajoute la météo de l'heure précédente (connue au moment de prédire)."""
    splits = {s: load_dataset("household", s) for s in ["train", "val", "test"]}
    start = min(d.index.min() for d in splits.values()) - pd.Timedelta(days=1)
    end = max(d.index.max() for d in splits.values())
    weather = load_weather(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    weather = weather.asfreq("h").shift(1).add_suffix("_lag_1")
    return {s: d.join(weather) for s, d in splits.items()}, list(weather.columns)


def appliances_splits():
    splits = {s: load_dataset("appliances", s) for s in ["train", "val", "test"]}
    return splits, APPLIANCES_WEATHER


def evaluate(splits, target, columns):
    model = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.03,
                         subsample=0.8, objective="reg:absoluteerror", random_state=42)
    model.fit(splits["train"][columns], splits["train"][target])
    metrics = {}
    for name in ["val", "test"]:
        error = model.predict(splits[name][columns]) - splits[name][target].to_numpy()
        metrics[f"{name}_mae"] = float(np.mean(np.abs(error)))
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(error ** 2)))
    return metrics


def main():
    rows = []
    mlflow.set_experiment("energy_prediction_weather")
    for dataset, loader in [("household", household_splits), ("appliances", appliances_splits)]:
        splits, weather_columns = loader()
        target = get_target(dataset)
        base = [c for c in splits["train"].columns if c != target and c not in weather_columns]
        for label, columns in [("sans_meteo", base), ("avec_meteo", base + weather_columns)]:
            metrics = evaluate(splits, target, columns)
            with mlflow.start_run(run_name=f"{dataset}_{label}"):
                mlflow.log_params({"dataset": dataset, "meteo": label, "n_features": len(columns)})
                mlflow.log_metrics(metrics)
            rows.append({"dataset": dataset, "version": label, **metrics})

    result = pd.DataFrame(rows).round(4)
    Path("results").mkdir(exist_ok=True)
    result.to_csv("results/weather_comparison.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
