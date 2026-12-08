# ResilienceFlow AI - Scenarios experimentaux

## 1. Objectif

Generer un dataset reproductible permettant la detection
des anomalies, la prediction des incidents, le diagnostic
des causes et l'evaluation des interventions.

Reference : cahier des charges V1.1.

## 2. Infrastructure surveillee

- Auth
- Customer
- Account
- Payment
- Transfer
- Notification

## 3. Scenarios experimentaux

### S01 - Fonctionnement normal

Type : normal.
Description : trafic bancaire normal avec fluctuations
aleatoires de la charge et des temps de reponse.

Objectif : apprendre le comportement normal des services.

### S02 - Surcharge brutale

Type : incident soudain.
Description : augmentation soudaine du volume de requetes.

Indicateurs :
- Hausse du CPU.
- Augmentation de la latence.
- Augmentation possible du taux d'erreurs.

Objectif : detection des anomalies.

### S03 - Degradation progressive de la latence

Type : incident progressif.
Description : augmentation graduelle du temps de reponse
d'un service jusqu'au franchissement du seuil critique.

Objectif : prediction et detection des incidents.

### S04 - Fuite memoire

Type : incident progressif.
Description : augmentation continue de la consommation
memoire d'un service dans un environnement controle.

Objectif : anticiper la saturation memoire.

### S05 - Saturation CPU progressive

Type : incident progressif.
Description : augmentation graduelle de la charge CPU
jusqu'a une degradation critique des performances.

Objectif : anticiper la saturation des ressources.

### S06 - Erreur de dependance

Type : incident de dependance.
Description : degradation ou indisponibilite controlee
d'un service utilise par d'autres microservices.

Objectif :
- Identifier la cause racine.
- Observer la propagation des erreurs.
- Identifier les services affectes.

## 4. Campagne experimentale

Nombre de types de scenarios : 6.
Nombre minimal d'executions par type : 20.
Nombre total minimal d'executions : 120.

Parametres variables :
- Service cible.
- Intensite de l'incident.
- Duree.
- Charge initiale.
- Bruit aleatoire.
- Graine aleatoire.

Chaque execution possede un identifiant unique.

La campagne devra etre automatisee et reproductible.

## 5. Metriques collectees

Frequence cible : 10 a 15 secondes.

- CPU.
- Memoire.
- Latence p95.
- Taux d'erreurs.
- Nombre de requetes.
- Volume de transactions.

## 6. Schema minimal du dataset

timestamp
run_id
scenario_id
variant_id
service_id
cpu_percent
memory_usage
latency_p95_ms
error_rate
request_rate
transaction_rate
incident_type
incident_start
root_cause
affected_services

Les informations relatives au scenario, a la cause
reelle et au debut futur de l'incident sont reservees
a la labellisation et a l'evaluation.

Elles ne doivent pas etre utilisees comme variables
predictives.

## 7. Strategie de labellisation

Detection :
0 = comportement normal.
1 = comportement anormal.

Prediction :
0 = aucun nouvel incident dans l'horizon cible.
1 = debut d'un incident dans l'horizon cible.

La prediction concerne principalement les scenarios
progressifs S03, S04 et S05.

Horizon cible : 1 a 5 minutes.

Les observations apres le debut de l'incident sont
exclues de l'evaluation de son anticipation.

Diagnostic :
- Service responsable.
- Services affectes.
- Instant de debut de l'incident.

## 8. Separation des donnees

Separer les donnees par execution avant de construire
les fenetres temporelles.

Repartition initiale proposee :
- Entrainement : 60 %.
- Validation : 20 %.
- Test : 20 %.

Reserver des variantes d'intensite non vues au test.

Aucune execution ne doit apparaitre dans plusieurs
ensembles.

Aucune information future ne doit etre utilisee dans
la construction des variables d'entree.

La repartition finale dependra de la quantite et de
la qualite des donnees disponibles.

## 9. Evaluation scientifique

- Precision, Recall et F1-score.
- ROC-AUC et PR-AUC.
- Fausses alertes par heure.
- Temps d'anticipation.
- Top-1 et Top-3 Accuracy.
- Mean Reciprocal Rank (MRR).
- Transactions en echec simulees.
- Cout des interventions.
- Risque residuel.

## 10. Securite et limites

- Infrastructure locale uniquement.
- Donnees bancaires fictives.
- Injection de pannes dans un environnement isole.
- Limitation des ressources Docker.
- Aucune action sur une infrastructure bancaire reelle.
- Validation humaine des interventions.
- Aucune garantie de performance en production.

## 11. Statut

Scenarios experimentaux definis.
Generation et validation des donnees prevues dans K05
et K07.

Date : 8 decembre 2026.
