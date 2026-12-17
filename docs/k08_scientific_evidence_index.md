# K08 - Scientific evidence and report index

## 1. Scientific objective

Compare unsupervised anomaly detection with
classical monitoring thresholds.

## 2. Experimental configuration

- Six banking microservices.
- 4958 main reference observations.
- 1296 strict reference observations.
- 48 training experiments represented.
- 12 Isolation Forest models.
- 200 trees per model.
- 216 samples per tree.
- Random seed: 42.
- Median imputation fitted on Train.
- Calibration: S01 validation observations.
- Calibration quantile: 95%.

## 3. Selected features

| Service | Candidate count | Selected count |
|---|---:|---:|
| account | 35 | 26 |
| auth | 35 | 28 |
| customer | 35 | 28 |
| notification | 35 | 25 |
| payment | 42 | 35 |
| transfer | 42 | 35 |

## 4. Observation-level evaluation

| Protocol | Method | Precision | Recall | F1 | FPR | Coverage |
|---|---|---:|---:|---:|---:|---:|
| common | thresholds | 100.00% | 43.82% | 60.93% | 0.00% | 34.59% |
| common | iforest_main | 95.54% | 57.53% | 71.81% | 5.56% | 34.59% |
| common | iforest_strict | 97.42% | 70.97% | 82.12% | 3.89% | 34.59% |
| operational | thresholds | 100.00% | 43.82% | 60.93% | 0.00% | 36.84% |
| operational | iforest_main | 80.91% | 57.53% | 67.24% | 6.38% | 72.93% |
| operational | iforest_strict | 76.97% | 70.97% | 73.85% | 9.97% | 72.93% |

## 5. Event-level evaluation

| Protocol | Method | Detected | Mean delay | Median delay |
|---|---|---:|---:|---:|
| common | iforest_main | 16/16 | 56.875 s | 35.00 s |
| common | iforest_strict | 16/16 | 38.750 s | 20.00 s |
| common | thresholds | 16/16 | 261.250 s | 295.00 s |
| operational | iforest_main | 16/16 | 56.875 s | 35.00 s |
| operational | iforest_strict | 16/16 | 38.750 s | 20.00 s |
| operational | thresholds | 16/16 | 261.250 s | 295.00 s |

## 6. Feature correlation analysis

| Service | Features | Strong pairs | Percentage |
|---|---:|---:|---:|
| account | 26 | 22 | 6.77% |
| auth | 28 | 23 | 6.08% |
| customer | 28 | 25 | 6.61% |
| notification | 25 | 22 | 7.33% |
| payment | 35 | 51 | 8.57% |
| transfer | 35 | 31 | 5.21% |

## 7. Classical monitoring abstentions

| Criterion | Unknown among abstentions |
|---|---:|
| cpu_threshold_hit | 0 |
| memory_threshold_hit | 2016 |
| latency_threshold_hit | 0 |
| errors_threshold_hit | 0 |

## 8. First classical alert criteria

| Scenario | Service | Delay (s) | Criteria |
|---|---|---:|---|
| S03 | account | 240 | latency_threshold_hit |
| S03 | customer | 240 | latency_threshold_hit |
| S03 | auth | 220 | latency_threshold_hit |
| S03 | account | 240 | latency_threshold_hit |
| S04 | account | 350 | memory_threshold_hit |
| S04 | customer | 350 | memory_threshold_hit |
| S04 | payment | 370 | memory_threshold_hit |
| S04 | account | 350 | memory_threshold_hit |
| S05 | account | 440 | cpu_threshold_hit |
| S05 | customer | 450 | cpu_threshold_hit |
| S05 | payment | 440 | cpu_threshold_hit |
| S05 | account | 450 | cpu_threshold_hit |
| S06 | account | 10 | errors_threshold_hit |
| S06 | customer | 10 | errors_threshold_hit |
| S06 | auth | 10 | errors_threshold_hit |
| S06 | account | 10 | errors_threshold_hit |

## 9. Architecture decision

Provisional choice: Isolation Forest Strict
combined with classical threshold monitoring.

The hybrid detector must be implemented and
evaluated separately before deployment claims.

Main models remain experimental references.

## 10. Scientific limitations

- Simulated banking infrastructure.
- Development-stage validation results.
- Temporally correlated observations.
- Only four validation experiments per fault scenario.
- Injection labels are experimental proxy labels.
- Calibration and evaluation share some run identities.
- Classical coverage depends on its abstention policy.
- Indirect service anomalies are not fully labelled.
- Correlation does not establish causality.
- Test partition remains locked.

## 11. Complete figure catalogue

| Figure | PNG | SVG |
|---|---|---|
| fig01_global_performance | [PNG](../results/figures/k08/fig01_global_performance.png) | [SVG](../results/figures/k08/fig01_global_performance.svg) |
| fig02_confusion_matrices | [PNG](../results/figures/k08/fig02_confusion_matrices.png) | [SVG](../results/figures/k08/fig02_confusion_matrices.svg) |
| fig03_detection_delays | [PNG](../results/figures/k08/fig03_detection_delays.png) | [SVG](../results/figures/k08/fig03_detection_delays.svg) |
| fig04_correlation_account | [PNG](../results/figures/k08/fig04_correlation_account.png) | [SVG](../results/figures/k08/fig04_correlation_account.svg) |
| fig05_correlation_auth | [PNG](../results/figures/k08/fig05_correlation_auth.png) | [SVG](../results/figures/k08/fig05_correlation_auth.svg) |
| fig06_correlation_customer | [PNG](../results/figures/k08/fig06_correlation_customer.png) | [SVG](../results/figures/k08/fig06_correlation_customer.svg) |
| fig07_correlation_notification | [PNG](../results/figures/k08/fig07_correlation_notification.png) | [SVG](../results/figures/k08/fig07_correlation_notification.svg) |
| fig08_correlation_payment | [PNG](../results/figures/k08/fig08_correlation_payment.png) | [SVG](../results/figures/k08/fig08_correlation_payment.svg) |
| fig09_correlation_transfer | [PNG](../results/figures/k08/fig09_correlation_transfer.png) | [SVG](../results/figures/k08/fig09_correlation_transfer.svg) |
| fig10_temporal_s03 | [PNG](../results/figures/k08/fig10_temporal_s03.png) | [SVG](../results/figures/k08/fig10_temporal_s03.svg) |
| fig11_temporal_s04 | [PNG](../results/figures/k08/fig11_temporal_s04.png) | [SVG](../results/figures/k08/fig11_temporal_s04.svg) |
| fig12_temporal_s05 | [PNG](../results/figures/k08/fig12_temporal_s05.png) | [SVG](../results/figures/k08/fig12_temporal_s05.svg) |
| fig13_temporal_s06 | [PNG](../results/figures/k08/fig13_temporal_s06.png) | [SVG](../results/figures/k08/fig13_temporal_s06.svg) |
| fig14_e1_global_performance | [PNG](../results/figures/k08/fig14_e1_global_performance.png) | [SVG](../results/figures/k08/fig14_e1_global_performance.svg) |
| fig15_e1_confusion_matrices | [PNG](../results/figures/k08/fig15_e1_confusion_matrices.png) | [SVG](../results/figures/k08/fig15_e1_confusion_matrices.svg) |
| fig16_e1_delay_by_scenario | [PNG](../results/figures/k08/fig16_e1_delay_by_scenario.png) | [SVG](../results/figures/k08/fig16_e1_delay_by_scenario.svg) |
| fig17_e1_recall_fpr_tradeoff | [PNG](../results/figures/k08/fig17_e1_recall_fpr_tradeoff.png) | [SVG](../results/figures/k08/fig17_e1_recall_fpr_tradeoff.svg) |
| fig18_e1_detection_delay_boxplot | [PNG](../results/figures/k08/fig18_e1_detection_delay_boxplot.png) | [SVG](../results/figures/k08/fig18_e1_detection_delay_boxplot.svg) |
| fig19_e1_operational_coverage | [PNG](../results/figures/k08/fig19_e1_operational_coverage.png) | [SVG](../results/figures/k08/fig19_e1_operational_coverage.svg) |
| fig20_e1_event_detection_timeline | [PNG](../results/figures/k08/fig20_e1_event_detection_timeline.png) | [SVG](../results/figures/k08/fig20_e1_event_detection_timeline.svg) |
| fig21_strong_correlations_by_service | [PNG](../results/figures/k08/fig21_strong_correlations_by_service.png) | [SVG](../results/figures/k08/fig21_strong_correlations_by_service.svg) |

## 12. Evidence directories

- results/validation/ml_readiness/
- results/validation/iforest/
- results/validation/e1_comparison/
- results/figures/k08/
- models/iforest/trained/

## 13. Related documentation

- k07_full_corpus_validation.md
- k08_e1_scientific_results.md

## 14. Conclusion

K08 development-stage evaluation completed.
Final generalization assessment remains pending.

Next phase: K09 - Supervised prediction.
