# Ajout des données météo

- Source : API Open-Meteo (historique, sans clé), position de Sceaux, variables température, humidité et vent
- `household` : météo de l'heure précédente, pour ne pas utiliser d'information future
- `appliances` : contient déjà des mesures météo, comparées en les retirant puis en les gardant
- Script : `python -m src.models.weather_compare`
- Résultats : `results/weather_comparison.csv` et experiment MLflow `energy_prediction_weather`
