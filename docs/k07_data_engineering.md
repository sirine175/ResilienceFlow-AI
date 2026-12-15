# K07 - Data Engineering and Feature Engineering

## Objective

Build a reproducible and leakage-aware data pipeline
for anomaly detection and critical state prediction.

## Pipeline stages

1. Automatic experiment inventory
2. Data consolidation and numeric validation
3. Temporal feature engineering
4. Critical state identification
5. Future critical onset labelling
6. Train/validation/test partition validation
7. Automated pipeline orchestration

## Data architecture

- Raw data: CSV and JSON
- Processed data: Apache Parquet
- Sampling interval: 10 seconds
- Warm-up exclusion: 60 seconds
- Temporal windows: 60 and 180 seconds
- Minimum metric coverage: 80 percent

## Feature engineering

- 15 base features
- 98 derived temporal features
- 113 candidate model features
- 5 technical identifiers

Features use current and historical measurements only.

## Prediction targets

- critical_next_60s
- critical_next_180s
- critical_next_300s

Unknown labels are preserved.
Incomplete future windows are excluded.

## Scientific validation

Initial training partition:
- 4 experiments
- 1692 raw observations
- 1548 enriched observations
- 24/24 prefix causality tests passed

Initial validation partition:
- 1 experiment
- 594 raw observations
- 558 enriched observations
- 6/6 prefix causality tests passed

## Leakage prevention

- Split by independent experiment
- No overlap between partitions
- Separate feature and target tables
- Technical identifiers excluded from model inputs
- Test partition locked
- Imputation and scaling reserved for ML pipelines

## Execution

python scripts/run_data_pipeline.py --split train

python scripts/run_data_pipeline.py --split validation

## Limitations

The complete experimental campaign is still running.

Current results validate the pipeline implementation,
not the final dataset or predictive performance.

Prediction labels currently focus on progressive
incident windows.

False alarm evaluation during normal operation
requires a complementary evaluation protocol.

Thresholds remain provisional and must be frozen
before final test evaluation.

## Status

Technical implementation validated on the available
training and validation experiments.

Final validation pending completion of K05.
