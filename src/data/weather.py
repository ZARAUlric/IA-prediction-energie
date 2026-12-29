"""Téléchargement de la météo historique (Open-Meteo, gratuit et sans clé).

Le jeu household a été mesuré à Sceaux (France).
"""
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE, LONGITUDE = 48.78, 2.29
VARIABLES = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
CACHE = Path("data/external/weather_sceaux.csv")


def load_weather(start: str, end: str) -> pd.DataFrame:
    """Météo horaire entre deux dates (AAAA-MM-JJ), gardée en cache."""
    if CACHE.exists():
        return pd.read_csv(CACHE, index_col="time", parse_dates=["time"])

    response = requests.get(URL, timeout=120, params={
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "start_date": start, "end_date": end,
        "hourly": ",".join(VARIABLES), "timezone": "Europe/Paris",
    })
    response.raise_for_status()

    df = pd.DataFrame(response.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.drop_duplicates("time").set_index("time")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE)
    return df
