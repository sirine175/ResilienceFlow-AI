# ResilienceFlow AI - Etat de l'art

## 1. Introduction

L'AIOps (Artificial Intelligence for IT Operations)
consiste a appliquer l'intelligence artificielle aux
operations informatiques afin de detecter les anomalies,
anticiper les incidents et faciliter leur diagnostic.

Dans une architecture bancaire distribuee, la defaillance
d'un composant peut affecter plusieurs services et
perturber les transactions.

## 2. Etude des solutions existantes

### 2.1 Dynatrace

Plateforme industrielle d'observabilite intelligente.

Fonctionnalites :
- Detection automatique des anomalies.
- Analyse causale des incidents.
- Cartographie des dependances.
- Intelligence predictive.

Positionnement de notre projet :
Developper un prototype local, reproductible et centre
sur la continuite des transactions bancaires.

Reference :
https://docs.dynatrace.com/docs/dynatrace-intelligence

### 2.2 MicroRCA - 2020

Approche scientifique de localisation des causes
de defaillance dans les architectures microservices.

Elle utilise un graphe pour modeliser la propagation
des anomalies entre les services et les machines.

Apport pour ResilienceFlow AI :
Justification de l'utilisation des graphes de dependances
pour enrichir le diagnostic des incidents.

Reference :
https://ieeexplore.ieee.org/document/9110353/

### 2.3 RCAEval

Benchmark scientifique pour l'evaluation des methodes
de Root Cause Analysis.

Caracteristiques :
- 735 cas de defaillance.
- 3 architectures microservices.
- 11 types de pannes.
- Donnees de telemetrie selon les sous-ensembles.
- Causes de defaillance annotees.

Utilisation dans notre projet :
Evaluation externe du moteur de diagnostic.

Limite :
La presence de donnees pre-incident exploitables
pour la prediction doit etre verifiee.

Reference :
https://github.com/phamquiluan/RCAEval

Publication :
https://arxiv.org/abs/2412.17015

### 2.4 Microsoft AIOpsLab - 2025

Framework de recherche permettant de generer des
charges de travail, injecter des pannes controlees,
collecter la telemetrie et evaluer des agents AIOps.

Apport pour ResilienceFlow AI :
Inspiration pour la conception des scenarios
experimentaux et la reproductibilite des tests.

Reference :
https://github.com/microsoft/AIOpsLab

Publication :
https://arxiv.org/abs/2501.06706

## 3. Positionnement scientifique

La detection des anomalies, la prediction des pannes,
le diagnostic par graphes et la remediation intelligente
existent deja dans la litterature.

Notre contribution vise une etude comparative
reproductible de la priorisation preventive des
interventions selon leur impact metier bancaire.

Le moteur prendra en consideration :
- Le risque estime de defaillance.
- Les dependances entre microservices.
- La criticite des services.
- Le volume des transactions exposees.
- Le cout et le delai des interventions.
- Le risque residuel.

## 4. Questions de recherche

RQ1 :
Le Machine Learning permet-il de mieux detecter et
anticiper les incidents que les seuils fixes ?

RQ2 :
Le graphe de dependances ameliore-t-il le classement
des causes probables par rapport au classement temporel ?

RQ3 :
La priorisation tenant compte de l'impact metier
permet-elle de reduire les transactions en echec
dans les scenarios simules ?

## 5. Protocole experimental

E1 : Seuils fixes vs Isolation Forest.

E2 : Logistic Regression vs Random Forest vs XGBoost.

E3 : Classement aleatoire vs temporel vs graphe.

E4 : Priorisation technique vs priorisation metier.

E5 : Validation du parcours complet de supervision,
prediction, diagnostic et recommandation.

## 6. Limites et validite scientifique

- Les donnees bancaires sont simulees.
- Les pannes brutales ne sont pas necessairement previsibles.
- Les scenarios synthetiques peuvent simplifier les incidents.
- Les donnees de test seront separees par execution.
- Des variantes non vues seront reservees au test.
- Les performances seront mesurees experimentalement.
- Les interventions restent soumises a validation humaine.
- L'originalite mondiale n'est pas encore demontree.

## 7. Conclusion

ResilienceFlow AI propose une plateforme AIOps
experimentale integrant la supervision predictive,
le diagnostic par graphes et la priorisation des
interventions selon leur impact sur les transactions.

La contribution sera evaluee par comparaison avec
des methodes de reference, conformement au cahier
des charges V1.1.

Statut : etude preliminaire de l'existant.
Date : 8 decembre 2026.
