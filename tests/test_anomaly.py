from src.models.anomaly import detect_anomalies


def test_pics_artificiels_detectes():
    result = detect_anomalies("household", n_points=500, contamination=0.02, n_injected=5)
    assert result["n_injected"] == 5
    assert result["n_injected_detected"] >= 4
