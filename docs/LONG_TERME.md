# Prédiction à 24 heures et 7 jours

Méthode directe : un seul modèle XGBoost reçoit le nombre d'heures à l'avance comme variable.
Il n'utilise que des valeurs connues au moment de la prévision. Il est entraîné au premier appel.

- Interface : onglet « Long terme »
- API : `POST /predict/horizon` avec `dataset`, `horizon` (1 à 168) et `offset`

## Résultats sur le jeu de test (MAE)

| Dataset | Horizon | Modèle | Même heure la semaine précédente |
|---|---|---|---|
| household | 24 h | 0,408 | 0,561 |
| household | 7 jours | 0,417 | 0,553 |
| appliances | 24 h | 163 | 233 |
| appliances | 7 jours | 227 | 278 |

Limite : les pics soudains restent mal prévus.
