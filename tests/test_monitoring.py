from fastapi.testclient import TestClient

from src.api.main import app


def test_metriques_exposees():
    client = TestClient(app)
    client.get("/")
    text = client.get("/metrics/").text
    assert "energy_requests_total" in text
    assert "energy_drift_psi" in text
    assert "energy_model_mae" in text
