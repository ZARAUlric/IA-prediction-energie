"""Métriques exposées à Prometheus sur /metrics.

Sans la bibliothèque prometheus_client, l'API fonctionne normalement sans métriques.
"""
import time

import joblib
import numpy as np

from src.data.loader import load_dataset, get_target, MODELS
from src.monitoring.drift import calculate_psi

try:
    from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
except ImportError:  # pragma: no cover
    make_asgi_app = None

if make_asgi_app:
    REQUESTS = Counter("energy_requests_total", "Requêtes reçues", ["path", "status"])
    LATENCY = Histogram("energy_request_seconds", "Temps de réponse", ["path"])
    PSI = Gauge("energy_drift_psi", "Dérive (PSI) entre train et test", ["dataset", "feature"])
    MAE = Gauge("energy_model_mae", "MAE du modèle XGBoost sur le test", ["dataset"])


def update_model_metrics():
    """Calcule la dérive et l'erreur du modèle, au démarrage de l'API."""
    for dataset in ["household", "appliances"]:
        try:
            target = get_target(dataset)
            train = load_dataset(dataset, "train")
            test = load_dataset(dataset, "test")
        except FileNotFoundError:
            continue
        for feature in [target, f"{target}_lag_24", f"{target}_rollmean_24"]:
            PSI.labels(dataset, feature).set(calculate_psi(train[feature], test[feature]))

        path = MODELS / f"xgboost_{dataset}.joblib"
        if path.exists():
            pred = joblib.load(path).predict(test.drop(columns=[target]))
            MAE.labels(dataset).set(np.mean(np.abs(pred - test[target].to_numpy())))


def setup_monitoring(app):
    if make_asgi_app is None:
        return

    @app.middleware("http")
    async def measure(request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "autre")
            if not request.url.path.startswith("/metrics"):
                REQUESTS.labels(path, str(status)).inc()
                LATENCY.labels(path).observe(time.perf_counter() - start)

    app.mount("/metrics", make_asgi_app())
    update_model_metrics()
