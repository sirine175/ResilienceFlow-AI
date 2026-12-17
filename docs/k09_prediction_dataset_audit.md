# K09 - Prediction Dataset Scientific Audit

## Target definition

A positive target indicates the onset of a
confirmed critical episode within the horizon.

Three consecutive hits of the same criterion
are required, sampled every 10 seconds.

The onset is distinct from its confirmation time.
Unknown labels are not converted into negatives.

## Operational target distributions

| Split | Horizon | Positive | Negative | Unknown | Coverage |
|---|---:|---:|---:|---:|---:|
| train | 60s | 511 | 14207 | 12516 | 54.04% |
| train | 180s | 1171 | 9600 | 16463 | 39.55% |
| train | 300s | 1354 | 6065 | 19815 | 27.24% |
| validation | 60s | 202 | 4635 | 4235 | 53.32% |
| validation | 180s | 428 | 3151 | 5493 | 39.45% |
| validation | 300s | 451 | 2026 | 6595 | 27.30% |

## Label transition audit

| Split | Horizon | Newly labelled | Lost labels | Contradictions |
|---|---:|---:|---:|---:|
| train | 60s | 5676 | 0 | 0 |
| train | 180s | 3640 | 0 | 0 |
| train | 300s | 2360 | 0 | 0 |
| validation | 60s | 1790 | 0 | 0 |
| validation | 180s | 1174 | 0 | 0 |
| validation | 300s | 774 | 0 | 0 |

## Scientific limitations

- Strong class imbalance, especially at 60 seconds.
- The current state must be known and below thresholds.
- Complete future horizons are required.
- Short scenarios S01, S02 and S06 have no usable
  300-second targets under the current protocol.
- Five-minute results cannot establish performance
  across all six scenarios.
- Sudden injected faults are not necessarily predictable.
- Scenario, phase and injection metadata are excluded
  from explanatory features.
- Test remains locked.

## Figures

- results/figures/k09/fig01_prediction_protocol_comparison.png
- results/figures/k09/fig02_label_distribution_train.png
- results/figures/k09/fig03_label_distribution_validation.png
- results/figures/k09/fig04_scenario_coverage_heatmap.png
- results/figures/k09/fig05_prediction_class_imbalance.png
