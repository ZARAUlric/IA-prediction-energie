# Détection d'anomalies

Le modèle Isolation Forest apprend sur les données d'entraînement, puis analyse les premières heures du jeu de test.
Variables utilisées : consommation, écarts avec la moyenne des 24 h précédentes, la veille et la semaine précédente, et heure.

- Interface : onglet « Anomalies »
- API : `POST /anomalies/detect` avec `dataset`, `n_points`, `contamination` et `n_injected`
- Test : des pics artificiels (+5 écarts-types) sont ajoutés pour vérifier qu'ils sont retrouvés

Limites : les données ne contiennent pas d'anomalies étiquetées, et le réglage `contamination` fixe la part de points signalés à l'entraînement. Le test ne porte que sur des pics artificiels nets.
