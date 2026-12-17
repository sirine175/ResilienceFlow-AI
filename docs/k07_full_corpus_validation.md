# K07 - Full Banking Corpus Validation

## 1. Experimental campaign

- Planned experiments: 120
- Completed experiments: 120
- Campaign coverage: 100%
- Scenarios: 6
- Experiments per scenario: 20
- Non-full experiments excluded: 7

## 2. Dataset partitions

| Partition | Experiments | Status |
|---|---:|---|
| Train | 72 | Processed |
| Validation | 24 | Processed |
| Test | 24 | Locked |

## 3. Data engineering results

| Indicator | Train | Validation |
|---|---:|---:|
| Feature rows | 27234 | 9072 |
| Target rows | 27234 | 9072 |
| Candidate features | 113 | 113 |
| Infinite values | 0 | 0 |
| Entirely missing features | 0 | 0 |
| Constant observed features | 25 | 25 |
| Processing time (s) | 124.712 | 72.412 |

Total processed observations: 36306.

All pipeline schema, alignment and partition isolation
controls passed.

## 4. Prediction label distribution

| Partition | Horizon | Positive | Negative | Unknown |
|---|---|---:|---:|---:|
| Train | 60s | 378 | 8664 | 18192 |
| Train | 180s | 923 | 6208 | 20103 |
| Train | 300s | 1037 | 4022 | 22175 |
| Validation | 60s | 125 | 2922 | 6025 |
| Validation | 180s | 316 | 2089 | 6667 |
| Validation | 300s | 348 | 1355 | 7369 |

Positive labels occur in 36 Train and 12 Validation
progressive experiments at each horizon.

No eligible positive prediction labels were observed
for Notification.

Unknown targets are excluded from supervised learning,
not converted into negative targets.

The current prediction protocol is conditional on
progressive incident phases. Operational evaluation
outside these phases remains necessary.

## 5. Isolation Forest reference preparation

- Initial candidates: 7560
- Candidates after quality filtering: 4968
- Known threshold violations excluded: 10
- Main reference cohort: 4958
- Strict reference cohort: 1296
- S01 reference observations: 1080
- Independent experiments represented: 48
- S01 experiments represented: 12
- Services covered: 6
- Explained unknown memory criteria: 3662
- Unexplained unknown criteria: 0

## 6. Engineering corrections

The S01 normal observation phase is named "observation",
not "incident".

Short baseline phases did not provide enough temporal
history after warm-up.

Memory thresholds remain unknown until the baseline
memory reference becomes causally available.

Two reference cohorts were created to study sensitivity
to normal-reference selection.

S02 and S06 are not represented in the selected training
references. This is a documented limitation.

The strict cohort does not guarantee absolute normality.
Cohort comparisons must consider sample size and
temporal-context differences.

## 7. Scientific safeguards

- No Train/Validation overlap.
- Feature selection fitted on Train only.
- No future information in explanatory variables.
- No automatic conversion of missing values to zero.
- No automatic conversion of unknown targets to zero.
- No Test processing during model development.
- No trained ML model at this stage.

## 8. Evidence

results/validation/data_engineering/
results/validation/ml_readiness/

## 9. Conclusion

Train and Validation data engineering: PASS.

K07 development-stage validation completed.
Final Test processing remains locked until model
selection and evaluation protocols are frozen.

Next phase: K08 - Isolation Forest.
