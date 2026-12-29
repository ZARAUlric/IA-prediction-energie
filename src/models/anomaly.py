"""Détection d'anomalies de consommation avec Isolation Forest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.data.loader import load_dataset, get_target


def build_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Niveau de consommation, écarts aux habitudes et heure."""
    value = df[target]
    return pd.DataFrame({
        "value": value,
        "diff_mean_24h": value - df[f"{target}_rollmean_24"],
        "diff_day": value - df[f"{target}_lag_24"],
        "diff_week": value - df[f"{target}_lag_168"],
        "hour": df["hour"],
    }, index=df.index)


def detect_anomalies(dataset: str, n_points: int = 500,
                     contamination: float = 0.01, n_injected: int = 0) -> dict:
    """Apprend sur le train, puis analyse les n_points premières lignes du test.

    n_injected ajoute des pics artificiels pour vérifier la détection.
    """
    target = get_target(dataset)
    train = load_dataset(dataset, "train")
    test = load_dataset(dataset, "test").head(n_points).copy()

    injected = np.array([], dtype=int)
    if n_injected > 0:
        rng = np.random.default_rng(42)
        injected = rng.choice(len(test), size=min(n_injected, len(test)), replace=False)
        col = test.columns.get_loc(target)
        test[target] = test[target].astype(float)
        test.iloc[injected, col] += 5 * train[target].std()

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    model.fit(build_features(train, target))
    flags = model.predict(build_features(test, target)) == -1

    return {
        "dataset": dataset,
        "timestamps": [str(t) for t in test.index],
        "values": [float(v) for v in test[target]],
        "anomalies": [int(i) for i in np.where(flags)[0]],
        "n_anomalies": int(flags.sum()),
        "n_injected": int(len(injected)),
        "n_injected_detected": int(flags[injected].sum()),
    }
