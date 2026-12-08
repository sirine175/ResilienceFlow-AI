# ResilienceFlow AI

> Observe. Predict. Diagnose. Recover.

## Présentation

ResilienceFlow AI est une plateforme AIOps de supervision
prédictive, de diagnostic intelligent et de priorisation
des interventions dans une architecture bancaire distribuée.

## Informations générales

- Réalisatrice : Sirine Elhoula
- Établissement : iTeam University
- Spécialité : Data Science et Intelligence Artificielle
- Organisation : projet individuel
- Durée : 21 jours
- Charge prévisionnelle : 105 heures
- Méthodologie : Kanban
- Cahier des charges : version 1.1

## Objectifs

- Superviser six microservices bancaires.
- Collecter les métriques en temps réel.
- Détecter les anomalies par Machine Learning.
- Anticiper les incidents progressifs.
- Identifier les causes probables des incidents.
- Analyser la propagation des défaillances.
- Prioriser les interventions selon leur impact métier.
- Visualiser les résultats dans un dashboard interactif.

## Architecture cible

```mermaid
flowchart TD
    A[Banking Microservices] --> B[Prometheus]
    B --> C[Data Engineering]
    C --> D[Anomaly Detection]
    C --> E[Failure Prediction]
    D --> F[Root Cause Analysis]
    E --> G[Decision Engine]
    F --> G
    G --> H[FastAPI]
    H --> I[Streamlit Dashboard]
```

## Technologies prévues

| Domaine | Technologies |
|---|---|
| Langage | Python 3.11 |
| Microservices | FastAPI |
| Infrastructure | Docker Compose |
| Observabilité | Prometheus |
| Data Engineering | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Graphes | NetworkX |
| Stockage | SQLite, Parquet |
| Visualisation | Streamlit, Plotly |
| Gestion de projet | GitHub Projects |

## Sources de données

- RCAEval : https://github.com/phamquiluan/RCAEval
- Dataset bancaire simulé à construire.
- Six types de scénarios expérimentaux.
- Minimum de 120 exécutions expérimentales.

## Documentation

- [Architecture technique](docs/architecture.md)
- [État de l'art](docs/state_of_the_art.md)
- [Scénarios expérimentaux](docs/scenarios.md)

## Planning Kanban

| Semaine | Objectif |
|---|---|
| S1 | Infrastructure et Data Engineering |
| S2 | Machine Learning et diagnostic |
| S3 | Intégration, simulation et livraison |

[Tableau Kanban](https://github.com/users/sirine175/projects/1)

## Contribution scientifique

Étudier la priorisation préventive des interventions
selon le risque technique, les dépendances entre services
et leur impact sur les transactions bancaires.

## Limites

- Infrastructure bancaire simulée.
- Aucune donnée bancaire confidentielle.
- Validation humaine des interventions.
- Aucune intervention automatique en production.
- Performances et originalité à évaluer expérimentalement.

## État du projet

Phase 1 : cadrage et conception.
Implémentation technique à venir.
