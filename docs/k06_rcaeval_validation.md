# K06 - RCAEval External Benchmark

## Objective

Evaluate the generalization of the ResilienceFlow AI
root cause analysis methodology on an independent
microservice architecture.

## Dataset

- Benchmark: RCAEval RE1-OB
- Architecture: Online Boutique
- Source: https://zenodo.org/records/14590730
- Repository: https://github.com/phamquiluan/RCAEval

## Exploratory analysis

- Total experimental cases: 125
- Unique case identifiers: 125
- Root cause services: 5
- Candidate services discovered: 13
- Fault categories: 5
- Temporal observations: 262751
- Distinct metric columns: 96
- Common metric columns: 24
- Median sampling interval: 1 second

## Numeric quality

- Missing values: 5243
- Invalid numeric values: 0
- Non-finite numeric values: 0
- Constant metric series: 322
- Usable metric series: 6429
- Eligible cases: 121/125
- Evaluation coverage: 96.8%
- Scoreable root causes: 121/121 eligible cases

## Excluded cases

- adservice_cpu_5
- checkoutservice_cpu_4
- productcatalogservice_cpu_3
- productcatalogservice_cpu_4

Four CPU cases do not satisfy the temporal quality
or evaluation window requirements.

## Harmonization

Metric families are mapped to a common taxonomy:
CPU, memory, latency, errors, traffic and other metrics.

Absolute measurement units are not assumed equivalent.
Normalization will use pre-incident baseline data.

## Evaluation protocol

- Baseline window: 120 seconds
- Incident window: 120 seconds
- Minimum temporal coverage: 90%
- Minimum metric coverage: 80%
- Top-1 Accuracy
- Top-3 Accuracy
- Mean Reciprocal Rank

## Data leakage prevention

- Separate ground truth from algorithm inputs.
- Do not use fault labels or case paths as features.
- Do not train on the external evaluation dataset.
- Report excluded cases and benchmark coverage.
- Count unavailable root cause candidates as failures.

## Limitations

The external architecture differs from the banking
architecture. Metric units and dependencies require
careful interpretation.

Graph-based external evaluation requires a verified
dependency graph.

No RCA performance is claimed at this stage.

## Deliverables

- scripts/explore_rcaeval.py
- scripts/audit_rcaeval.py
- scripts/harmonize_rcaeval.py
- case_inventory.csv
- dataset_summary.json
- numeric_audit.json
- metric_quality.csv
- evaluation_manifest.csv
- ground_truth.csv
- metric_mapping.csv
- excluded_cases.csv
- evaluation_protocol.json

## Status

Dataset acquisition, exploration, numeric audit,
harmonization and evaluation protocol completed.
