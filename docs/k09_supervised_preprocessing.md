# K09 - Supervised preprocessing

## Methodology

- Median imputation fitted on Train.
- StandardScaler fitted on imputed Train.
- Six service categories encoded with OneHotEncoder.
- Unknown service categories rejected.
- No synthetic oversampling.
- Balanced weights computed separately per horizon.
- Saved preprocessors verified by reloaded inference.

## Results

| Horizon | Rows | Numeric | One-hot | Final features | Missing before | Missing after |
|---|---:|---:|---:|---:|---:|---:|
| 60s | 14718 | 69 | 6 | 75 | 79528 | 0 |
| 180s | 10771 | 59 | 6 | 65 | 40128 | 0 |
| 300s | 7419 | 52 | 6 | 58 | 0 | 0 |

## Class imbalance

| Horizon | Negative weight | Positive weight |
|---|---:|---:|
| 60s | 0.517984 | 14.401174 |
| 180s | 0.560990 | 4.599061 |
| 300s | 0.611624 | 2.739660 |

## Scientific safeguards

- Validation and Test were not accessed.
- Original observed values preserved during imputation.
- Standardization does not imply Gaussian distributions.
- Class weighting does not change class frequencies.
- Fold-specific preprocessing is required for cross-validation.
- Feature selection must also be refitted inside CV folds.
- No classifier has been trained.

## Figures

- results/figures/k09/fig12_balanced_class_weights.png
- results/figures/k09/fig13_missing_values_before_imputation.png
- results/figures/k09/fig14_standardization_distributions.png
