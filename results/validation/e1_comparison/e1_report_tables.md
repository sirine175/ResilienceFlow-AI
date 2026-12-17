# E1 - Classical thresholds vs Isolation Forest

Partition: Validation

Results are development-stage estimates.
Test remains locked.

## Observation-level results

| Protocol | Method | Precision | Recall | F1 | FPR | Coverage |
|---|---|---:|---:|---:|---:|---:|
| common | thresholds | 100.00% | 43.82% | 60.93% | 0.00% | 34.59% |
| common | iforest_main | 95.54% | 57.53% | 71.81% | 5.56% | 34.59% |
| common | iforest_strict | 97.42% | 70.97% | 82.12% | 3.89% | 34.59% |
| operational | thresholds | 100.00% | 43.82% | 60.93% | 0.00% | 36.84% |
| operational | iforest_main | 80.91% | 57.53% | 67.24% | 6.38% | 72.93% |
| operational | iforest_strict | 76.97% | 70.97% | 73.85% | 9.97% | 72.93% |

## Event-level results

| Protocol | Method | Detected | Mean delay (s) | Median delay (s) |
|---|---|---:|---:|---:|
| common | iforest_main | 16/16 | 56.88 | 35.00 |
| common | iforest_strict | 16/16 | 38.75 | 20.00 |
| common | thresholds | 16/16 | 261.25 | 295.00 |
| operational | iforest_main | 16/16 | 56.88 | 35.00 |
| operational | iforest_strict | 16/16 | 38.75 | 20.00 |
| operational | thresholds | 16/16 | 261.25 | 295.00 |

## Scientific limitations

- Experimental injection labels are not absolute anomaly labels.
- Indirectly affected services are not binary ground truth.
- Delays start at the first observed injection sample.
- Delay statistics concern detected events only.
- Temporal observations are correlated.
- Validation runs are not a fully independent final test.
- The baseline uses instantaneous thresholds without persistence.
