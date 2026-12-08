# ResilienceFlow AI - Architecture technique

## 1. Objectif

Concevoir une plateforme AIOps capable de surveiller une
infrastructure bancaire distribuée, détecter les anomalies,
anticiper les incidents, identifier leurs causes probables
et recommander des interventions préventives.

Référence : cahier des charges V1.1.

## 2. Microservices bancaires

| Service | Responsabilité | Port local prévu |
|---|---|---|
| Auth | Authentification | 8001 |
| Customer | Gestion des clients | 8002 |
| Account | Gestion des comptes | 8003 |
| Payment | Gestion des paiements | 8004 |
| Transfer | Gestion des virements | 8005 |
| Notification | Notifications | 8006 |

Les six microservices utilisent un gabarit FastAPI commun.

Une base de données partagée contient uniquement des
données bancaires fictives.

## 3. Graphe de dépendances

Une arête A --> B signifie que le service A dépend
du service B.

```mermaid
flowchart TD
    TG[Traffic Generator] --> AUTH[Auth]
    TG --> PAY[Payment]
    TG --> TR[Transfer]

    AUTH --> CUS[Customer]
    PAY --> AUTH
    PAY --> ACC[Account]
    PAY --> NOTIF[Notification]
    TR --> AUTH
    TR --> ACC
    TR --> NOTIF

    CUS --> DB[(Banking Database)]
    ACC --> DB
```

Une défaillance peut se propager vers les services
qui dépendent du composant défaillant.

Le graphe sera implémenté avec NetworkX.

## 4. Architecture globale

```mermaid
flowchart TD
    A[Infrastructure bancaire simulée]
    B[Prometheus et logs structurés]
    C[Data Engineering - Pandas]
    D[Isolation Forest]
    E[Logistic Regression - RF - XGBoost]
    F[Root Cause Analysis - NetworkX]
    G[Moteur décisionnel]
    H[Backend FastAPI]
    I[Dashboard Streamlit et Plotly]

    A --> B
    B --> C
    C --> D
    C --> E
    D --> F
    E --> G
    F --> G
    G --> H
    H --> I
```

## 5. Collecte des données

Métriques collectées toutes les 10 à 15 secondes :

- CPU
- Mémoire
- Latence p95
- Taux d'erreur
- Nombre de requêtes
- Volume de transactions

Stockage : Parquet et SQLite.

Sources :
- Infrastructure bancaire simulée.
- RCAEval pour l'évaluation du diagnostic.

## 6. Intelligence artificielle

### Détection d'anomalies
- Baseline à seuils fixes.
- Isolation Forest.

### Prédiction des incidents
- Logistic Regression.
- Random Forest.
- XGBoost.
- LSTM en option.

Horizon cible : 1 à 5 minutes pour les incidents
présentant des signes précurseurs.

### Root Cause Analysis
- Classement aléatoire.
- Classement temporel.
- Classement enrichi par le graphe NetworkX.

### Moteur décisionnel
- Probabilité estimée d'incident.
- Criticité du service.
- Transactions potentiellement exposées.
- Coût et délai des interventions.
- Risque résiduel.

Les interventions sont simulées et soumises à
une validation humaine.

## 7. Technologies

- Python 3.11
- FastAPI
- Docker Compose
- Prometheus
- Pandas et NumPy
- Scikit-learn
- XGBoost
- NetworkX
- Streamlit et Plotly
- SQLite et Parquet
- GitHub et GitHub Projects

## 8. Contraintes

- Projet individuel.
- Durée : 21 jours.
- Charge prévisionnelle : 105 heures.
- Méthodologie : Kanban.
- Exécution locale sous Windows 11.
- Aucune donnée bancaire réelle.
- Aucune réparation automatique en production.
- Priorité absolue aux fonctionnalités du MVP.

## 9. Statut

Architecture cible initiale.
Implémentation et validation technique à réaliser
pendant les prochaines cartes Kanban.
