# K09 - Logistic Regression calibration

## Protocol

- Validation split by complete experimental runs.
- 12 calibration runs and 12 evaluation runs.
- Two runs per scenario in each role.
- Sigmoid calibration fitted on raw model logits.
- Threshold selection by maximum F2.
- Ties resolved using the highest threshold.
- Original trained models preserved.
- Unknown future targets excluded from calibration.
- Test remains locked.

## Calibration-fit diagnostics

| Horizon | Variant | Threshold | Brier before | Brier after | Precision | Recall | F2 |
|---|---|---:|---:|---:|---:|---:|---:|
| 60s | standard | 0.13260 | 0.02841 | 0.02801 | 0.3756 | 0.7184 | 0.6076 |
| 60s | balanced | 0.09146 | 0.07446 | 0.03110 | 0.3360 | 0.8058 | 0.6297 |
| 180s | standard | 0.15634 | 0.04465 | 0.04456 | 0.6063 | 0.8365 | 0.7775 |
| 180s | balanced | 0.16866 | 0.06946 | 0.04595 | 0.5880 | 0.8510 | 0.7811 |
| 300s | standard | 0.39628 | 0.04303 | 0.04181 | 0.8634 | 0.8389 | 0.8437 |
| 300s | balanced | 0.36983 | 0.06761 | 0.04169 | 0.8551 | 0.8389 | 0.8421 |

## Scientific limitations

- Reported calibration metrics are in-sample
  diagnostics on the calibration subset.
- The same calibration subset selects thresholds.
- F2 is a recall-oriented experimental objective,
  not a validated business cost function.
- Independent calibration quality must be assessed
  on the reserved evaluation runs.
- Five-minute targets exclude short scenarios.
- No final model selection performed.
