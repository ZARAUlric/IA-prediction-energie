# Monitoring et CI

## Monitoring

- Prometheus (http://localhost:9090) lit les métriques de l'API sur `/metrics/`
- Grafana (http://localhost:3000, identifiant et mot de passe initiaux : admin / admin) : tableau de bord « Prédiction énergie »
- Métriques : requêtes, temps de réponse, erreurs, dérive des données (PSI), MAE du modèle XGBoost
- Alertes : API hors ligne, dérive (PSI > 0,2), erreurs serveur
- Notifications : dans Grafana, créer un « Contact point » (Slack ou e-mail ; l'e-mail demande un serveur SMTP)

Limite : la dérive et la MAE sont calculées sur le jeu de test au démarrage de l'API,
car les valeurs réelles des prédictions en production ne sont pas disponibles.

## Intégration continue

À chaque push, GitHub Actions installe les dépendances, lance les tests puis construit l'image Docker
(`.github/workflows/ci.yml`).

Déploiement continu : après un push sur `main`, si les tests et la construction réussissent, le workflow
appelle le « Deploy Hook » de Render, enregistré dans le secret GitHub `RENDER_DEPLOY_HOOK`.
