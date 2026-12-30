# Frontend - Interface Gradio

Interface web du projet de prediction de consommation energetique.

## Lancer l'interface

Depuis la racine du projet:

```powershell
python front/app.py
```

Interface accessible sur `http://localhost:7860`.

## Mode recommande (API + Frontend ensemble)

```powershell
python deploy_app.py
```

- API: `http://localhost:8000` (docs: `/docs`)
- Frontend: `http://localhost:8000/ui`

## Interfaces disponibles

1. **Vue d'ensemble** : informations sur les datasets (cible, features, periodes, volumes).
2. **Exploration des donnees** : apercu des echantillons train/val/test + graphique temporel.
3. **Features** : liste des features utilisees par dataset.
4. **Prediction** : formulaire de prediction (Household / Appliances), chargement du modele via API, prediction temps reel.
5. **Prevision long terme** : prevision multi-horizon (24h / 7 jours) avec comparaison au reel.
6. **Anomalies** : detection d'anomalies sur une fenetre de consommation.
7. **Comparaison modeles** : tableau et graphique des metriques depuis `results/`.
8. **Monitoring drift** : visualisation du rapport de drift depuis `monitoring/`.
9. **API Status** : verification de l'etat de l'API.

## Notes

- Les onglets **Comparaison** et **Monitoring drift** fonctionnent a partir des fichiers locaux du projet.
- Les onglets **Prediction**, **Prevision long terme**, **Anomalies** et l'exploration API necessitent l'API backend.
- Variables utiles:
  - `API_URL` (defaut: `http://localhost:8000`)
  - `PORT` (pour `deploy_app.py`)
