# K09 - Logistic Regression evaluation

## Protocol

- Twelve evaluation runs, disjoint from calibration.
- Six trained and calibrated classifiers.
- Same labelled observations for both LR variants.
- Majority baseline with Train prevalence.
- Comparison of raw 0.5 and calibrated decisions.
- No models or thresholds modified.

## Final observation-level metrics

| Horizon | Variant | Precision | Recall | F1 | F2 | ROC-AUC | AP | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 60s | majority | nan | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0411 | 0.03943 |
| 60s | standard | 0.4607 | 0.8283 | 0.5921 | 0.7143 | 0.9705 | 0.7107 | 0.02198 |
| 60s | balanced | 0.3644 | 0.9091 | 0.5202 | 0.6998 | 0.9749 | 0.6159 | 0.02533 |
| 180s | majority | nan | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1237 | 0.10865 |
| 180s | standard | 0.5040 | 0.8591 | 0.6353 | 0.7530 | 0.9582 | 0.8562 | 0.04135 |
| 180s | balanced | 0.4712 | 0.8545 | 0.6074 | 0.7349 | 0.9500 | 0.8177 | 0.04831 |
| 300s | majority | nan | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1946 | 0.15691 |
| 300s | standard | 0.8109 | 0.8042 | 0.8075 | 0.8055 | 0.9459 | 0.8856 | 0.05558 |
| 300s | balanced | 0.7579 | 0.7958 | 0.7764 | 0.7880 | 0.9417 | 0.8748 | 0.05967 |

## Event-level anticipation

| Horizon | Variant | Anticipated onsets | Mean lead (s) | Median lead (s) |
|---|---|---:|---:|---:|
| 60s | balanced | 22/22 | 44.55 | 55.00 |
| 60s | standard | 20/22 | 46.00 | 55.00 |
| 180s | balanced | 19/21 | 108.42 | 110.00 |
| 180s | standard | 19/21 | 108.95 | 110.00 |
| 300s | balanced | 11/11 | 197.27 | 180.00 |
| 300s | standard | 11/11 | 197.27 | 180.00 |

## Scientific limitations

- Only currently eligible states receive predictions.
- Unknown future targets are not treated as negatives.
- No separate feature-completeness rejection rule.
- Event results concern target-associated onsets only.
- Lead times concern successfully anticipated onsets.
- Five-minute targets exclude S01, S02 and S06.
- Probabilities refer to simulated critical states, not real failures.
- Evaluation remains part of model development.
- The final Test partition remains locked.
