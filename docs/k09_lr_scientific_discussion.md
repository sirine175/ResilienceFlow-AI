# K09 - Scientific visualization and discussion

## Evaluation protocol

- Twelve reserved evaluation experiments.
- Calibration and evaluation runs are disjoint.
- Six Logistic Regression models.
- Test partition not accessed.

## Comparative results

| Horizon | Standard F2 | Balanced F2 | Standard AP | Balanced AP | Provisional choice |
|---|---:|---:|---:|---:|---|
| 60s | 0.7143 | 0.6998 | 0.7107 | 0.6159 | standard |
| 180s | 0.7530 | 0.7349 | 0.8562 | 0.8177 | standard |
| 300s | 0.8055 | 0.7880 | 0.8856 | 0.8748 | standard |

## Interpretation

- Standard has the highest F2 at all horizons.
- Balanced anticipates all 22 eligible 60s onsets.
- Standard generates fewer false positives in S01.
- Calibration improves Brier for all balanced models.
- Standard Brier slightly worsens at 60s and 180s.
- Variant selection is provisional.

## Limitations

- Temporal observations are correlated.
- Five-minute labels exclude S01, S02 and S06.
- False positive counts refer to observation-level decisions.
- Eligible onsets are not all critical episodes.
- Mean lead time includes anticipated onsets only.
- Signed coefficients are not causal effects.
- Separate horizon probabilities are not constrained
  to be monotonically increasing.
- Final generalization must be assessed on Test.

## Figures

- results/figures/k09/fig15_lr_roc_curves.png
- results/figures/k09/fig16_lr_precision_recall.png
- results/figures/k09/fig17_lr_reliability_diagrams.png
- results/figures/k09/fig18_lr_confusion_matrices.png
- results/figures/k09/fig19_lr_threshold_optimization.png
- results/figures/k09/fig20_lr_signed_coefficients.png
- results/figures/k09/fig21_lr_anticipation_boxplots.png
- results/figures/k09/fig22_lr_temporal_prediction_examples.png
- results/figures/k09/fig23_lr_normal_false_positives.png
- results/figures/k09/fig24_lr_brier_comparison.png
