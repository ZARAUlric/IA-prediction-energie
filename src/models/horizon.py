"""Prédiction à plusieurs heures (24 h ou 7 jours) avec un seul modèle XGBoost.

Méthode directe : l'horizon h est une variable du modèle, qui n'utilise que des
valeurs connues au moment de la prévision (pas d'approche récursive).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data.loader import load_dataset, get_target

MAX_HORIZON = 168


def load_series(dataset: str, split: str) -> pd.Series:
    """Série horaire de la consommation (les heures manquantes restent vides)."""
    return load_dataset(dataset, split)[get_target(dataset)].astype(float).asfreq("h")


def make_features(series: pd.Series, origins: np.ndarray, steps: np.ndarray) -> pd.DataFrame:
    """origins : position de la dernière heure connue ; steps : heures à l'avance."""
    values = series.to_numpy()
    target_time = series.index[origins] + pd.to_timedelta(steps, unit="h")
    days_back = 24 * np.ceil(steps / 24).astype(int)
    return pd.DataFrame({
        "step": steps,
        "hour": target_time.hour,
        "dayofweek": target_time.dayofweek,
        "month": target_time.month,
        "last": values[origins],
        "mean_24h": series.rolling(24, min_periods=1).mean().to_numpy()[origins],
        "mean_7d": series.rolling(168, min_periods=1).mean().to_numpy()[origins],
        "same_hour_day": values[origins + steps - days_back],
        "same_hour_week": values[origins + steps - 168],
    })


def make_pairs(series: pd.Series, n_per_origin: int, seed: int):
    rng = np.random.default_rng(seed)
    origins = np.repeat(np.arange(168, len(series) - MAX_HORIZON), n_per_origin)
    steps = rng.integers(1, MAX_HORIZON + 1, size=len(origins))
    y = series.to_numpy()[origins + steps]
    keep = ~np.isnan(y)
    return origins[keep], steps[keep], y[keep]


@lru_cache(maxsize=2)
def get_model(dataset: str) -> XGBRegressor:
    """Charge le modèle préparé, sinon l'entraîne au premier appel."""
    saved = Path(f"models/horizon_{dataset}.json")
    if saved.exists():
        model = XGBRegressor()
        model.load_model(saved)
        return model

    series = load_series(dataset, "train")
    origins, steps, y = make_pairs(series, 6, seed=42)
    model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.03,
                         subsample=0.8, objective="reg:absoluteerror", random_state=42)
    model.fit(make_features(series, origins, steps), y)
    return model


@lru_cache(maxsize=4)
def evaluate(dataset: str, horizon: int) -> dict:
    """MAE sur le test, comparée à « même heure la semaine précédente »."""
    series = load_series(dataset, "test")
    origins, steps, y = make_pairs(series, 12, seed=0)
    mask = steps <= horizon
    X, y = make_features(series, origins[mask], steps[mask]), y[mask]
    known = X["same_hour_week"].notna().to_numpy()
    pred = get_model(dataset).predict(X[known])
    return {
        "mae": float(np.mean(np.abs(pred - y[known]))),
        "mae_baseline": float(np.mean(np.abs(X["same_hour_week"].to_numpy()[known] - y[known]))),
    }


def forecast(dataset: str, horizon: int = 24, offset: int = 0) -> dict:
    """Prévoit les `horizon` heures suivant un point de départ du jeu de test."""
    series = load_series(dataset, "test")
    origin = min(168 + offset, len(series) - horizon - 1)
    steps = np.arange(1, horizon + 1)
    origins = np.full(horizon, origin)
    pred = get_model(dataset).predict(make_features(series, origins, steps))
    actual = series.iloc[origin + steps]
    return {
        "dataset": dataset,
        "horizon": horizon,
        "timestamps": [str(t) for t in actual.index],
        "predictions": [float(v) for v in pred],
        "actual": [None if np.isnan(v) else float(v) for v in actual],
        **evaluate(dataset, horizon),
    }
