# Déploiement Docker et suivi MLflow

## Services

| Service | Rôle | Adresse |
|---|---|---|
| api | API FastAPI | http://localhost:8000 |
| front | Interface Gradio | http://localhost:7860 |
| mlflow | Suivi des entraînements et Model Registry | http://localhost:5000 |

## Prérequis

- Docker et Docker Compose
- L'archive de données `energie_data_v1.zip`, à décompresser dans `data/processed` :

```bash
mkdir -p data/processed
unzip -o energie_data_v1.zip -d data/processed
```

## Lancer l'application

Depuis la racine du projet :

```bash
sudo docker compose up -d --build
sudo docker compose ps          # état des services
sudo docker compose logs -f api # journaux de l'API
sudo docker compose down        # arrêt
```

L'historique MLflow est conservé dans le volume `mlflow_data`. La commande `docker compose down -v` le supprime.

## Entraîner les modèles

Valeurs possibles : `--model` = `xgboost` ou `random_forest`, `--dataset` = `household` ou `appliances`.

```bash
sudo docker compose run --rm api python -m src.models.train --model xgboost --dataset household
```

Chaque entraînement est enregistré dans l'experiment `energy_prediction_<dataset>` avec ses paramètres et ses métriques (MAE, RMSE, MAPE). Le modèle est aussi sauvegardé dans `models/`.

## Model Registry

1. Dans MLflow, ouvrir l'entraînement voulu et copier son Run ID.
2. Enregistrer le modèle (il passe en Staging) :

```bash
sudo docker compose run --rm api python -m src.mlops.registry --action register --model_name xgboost_household --run_id RUN_ID
```

3. Le promouvoir en Production, avec le numéro de version affiché à l'étape 2 :

```bash
sudo docker compose run --rm api python -m src.mlops.registry --action promote --model_name xgboost_household --version 1
```

Les « stages » sont dépréciés depuis MLflow 2.9 : les avertissements `FutureWarning` sont attendus avec la version utilisée.

## Limite connue

L'API charge les fichiers du dossier `models/`, et non la version « Production » du Model Registry.
