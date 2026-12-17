# K08 - Experimentation E1

## Objectif

Comparer la surveillance classique et Isolation Forest
sur des perturbations bancaires controlees.

## Protocole

- Partition Validation : 24 experiences.
- Corpus annote : 3192 observations.
- Corpus commun : 1104 observations.
- Incidents directement injectes : 16.
- Calibration exclue de la classification.
- Partition Test non consultee.

## Performances sur le corpus commun

| Methode | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| Classique | 100.00% | 43.82% | 60.93% | 0.00% |
| IF Main | 95.54% | 57.53% | 71.81% | 5.56% |
| IF Strict | 97.42% | 70.97% | 82.12% | 3.89% |

## Resultats operationnels

| Methode | Precision | Recall | F1 | FPR | Couverture |
|---|---:|---:|---:|---:|---:|
| Classique | 100.00% | 43.82% | 60.93% | 0.00% | 36.84% |
| IF Main | 80.91% | 57.53% | 67.24% | 6.38% | 72.93% |
| IF Strict | 76.97% | 70.97% | 73.85% | 9.97% | 72.93% |

## Detection evenementielle

| Methode | Incidents detectes | Delai moyen (s) | Delai median (s) |
|---|---:|---:|---:|
| Classique | 16/16 | 261.250 | 295.00 |
| IF Main | 16/16 | 56.875 | 35.00 |
| IF Strict | 16/16 | 38.750 | 20.00 |

## Interpretation scientifique

Isolation Forest Strict reduit le delai moyen de detection de 85.17% par rapport aux seuils classiques.

La methode classique reste plus rapide sur S06.
Une architecture hybride est donc proposee.
Elle devra faire l'objet d'une evaluation specifique.

Les correlations de Spearman ont identifie 174 paires fortement correlees.
La redondance doit etre etudiee sans assimiler correlation et causalite.

## Limites scientifiques

- Resultats de developpement sur Validation.
- Observations temporelles correlees.
- Seulement 4 experiences par scenario de faute.
- Une injection ne garantit pas une anomalie observable immediate.
- Les scores ne sont pas des probabilites de panne.
- Les abstentions ne sont pas des decisions normales.
- Aucun effet d'intervention metier encore demontre.
- Le Test reste verrouille.

## Figures

- results/figures/k08/fig14_e1_global_performance.png
- results/figures/k08/fig15_e1_confusion_matrices.png
- results/figures/k08/fig16_e1_delay_by_scenario.png
- results/figures/k08/fig17_e1_recall_fpr_tradeoff.png
- results/figures/k08/fig18_e1_detection_delay_boxplot.png
- results/figures/k08/fig19_e1_operational_coverage.png
- results/figures/k08/fig20_e1_event_detection_timeline.png
- results/figures/k08/fig21_strong_correlations_by_service.png
