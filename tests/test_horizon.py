from src.models.horizon import forecast


def test_prevision_24h_et_7_jours():
    for horizon in (24, 168):
        result = forecast("household", horizon=horizon)
        assert len(result["predictions"]) == horizon
        assert result["mae"] > 0
