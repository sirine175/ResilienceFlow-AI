# K09 - Supervised feature selection

## Methodology

- Train partition only.
- Independent feature selection for each horizon.
- Minimum completeness: 80%.
- Constant features removed.
- Current and historical metrics only.
- Service retained as a categorical variable.
- Transaction throughput excluded from the pooled baseline.
- Scenario, phase, injection and identifiers excluded.
- Spearman association is descriptive, not causal.
- Strongly correlated features are not removed automatically.

## Results

| Horizon | Training rows | Candidates | Selected | Strong pairs |
|---|---:|---:|---:|---:|
| 60s | 14718 | 96 | 69 | 118 |
| 180s | 10771 | 96 | 59 | 105 |
| 300s | 7419 | 96 | 52 | 90 |

## Interpretation limitations

- Pooled correlations can reflect service differences.
- Temporal samples are not independent.
- Association does not establish predictive importance.
- Multicollinearity may affect coefficient interpretation.
- No supervised model has been trained yet.
- Five-minute targets cover progressive scenarios only.
- Test remains locked.

## Figures

- results/figures/k09/fig06_feature_correlation_60s.png
- results/figures/k09/fig09_target_association_60s.png
- results/figures/k09/fig07_feature_correlation_180s.png
- results/figures/k09/fig10_target_association_180s.png
- results/figures/k09/fig08_feature_correlation_300s.png
- results/figures/k09/fig11_target_association_300s.png
