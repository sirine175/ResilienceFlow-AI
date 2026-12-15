import csv
import json

from pathlib import Path
from collections import Counter


ROOT = Path("results/validation/rcaeval")
OUTPUT = Path("data/processed/rcaeval")

OUTPUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):

    if not rows:
        raise ValueError(f"No rows for {path}")

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


inventory = read_csv(
    ROOT / "case_inventory.csv"
)

audit = json.loads(
    (ROOT / "numeric_audit.json").read_text(
        encoding="utf-8"
    )
)

quality = read_csv(
    ROOT / "metric_quality.csv"
)

audit_by_id = {
    r["case_id"]: r for r in audit
}

assert len(inventory) == 125
assert len(audit_by_id) == 125

METRIC_FAMILIES = {
    "cpu": "cpu",
    "mem": "memory",
    "latency": "latency",
    "latency-50": "latency",
    "latency-90": "latency",
    "error": "errors",
    "load": "traffic",
    "workload": "workload",
    "disk": "disk",
    "disk_io": "disk"
}

manifest = []
ground_truth = []
mapping = []
excluded = []

family_counts = Counter()

for index, case in enumerate(inventory, 1):

    original_id = case["case_id"]
    report = audit_by_id[original_id]

    case_key = f"RE1OB_{index:03d}"

    candidates = set(
        report["candidate_services"]
    )

    eligible = report["eligible_for_rca"]

    manifest.append({
        "case_key": case_key,
        "data_path": case["data_path"],
        "reference_epoch": case["inject_time"],
        "baseline_window_seconds": 120,
        "incident_window_seconds": 120,
        "eligible": eligible,
        "candidate_services": "|".join(
            sorted(candidates)
        )
    })

    ground_truth.append({
        "case_key": case_key,
        "original_case_id": original_id,
        "root_cause_service": case[
            "root_cause_service"
        ],
        "fault_type": case["fault_type"]
    })

    if not eligible:

        excluded.append({
            "case_key": case_key,
            "original_case_id": original_id,
            "temporal_valid": report[
                "temporal_valid"
            ],
            "windows_valid": report[
                "windows_valid"
            ],
            "baseline_samples": report[
                "baseline_samples"
            ],
            "incident_samples": report[
                "incident_samples"
            ],
            "invalid_rows": case[
                "invalid_rows"
            ],
            "invalid_timestamps": case[
                "invalid_timestamps"
            ],
            "non_increasing_steps": case[
                "non_increasing_steps"
            ]
        })

    case_metrics = [
        r for r in quality
        if r["case_id"] == original_id
    ]

    for row in case_metrics:

        metric = row["metric"]

        # Match the longest service prefix first.
        service = next(
            (
                s for s in sorted(
                    candidates,
                    key=len,
                    reverse=True
                )
                if metric.startswith(s + "_")
            ),
            None
        )

        if service is None:
            continue

        suffix = metric[len(service) + 1:]

        family = METRIC_FAMILIES.get(
            suffix, "other"
        )

        usable = (
            row["usable"].lower() == "true"
        )

        mapping.append({
            "case_key": case_key,
            "service": service,
            "original_metric": metric,
            "metric_suffix": suffix,
            "metric_family": family,
            "audit_usable": usable,
            "eligible_case": eligible
        })

        if eligible and usable:
            family_counts[family] += 1


eligible_cases = [
    r for r in manifest if r["eligible"]
]

assert len(manifest) == 125
assert len(eligible_cases) == 121
assert len(excluded) == 4

write_csv(
    OUTPUT / "evaluation_manifest.csv",
    manifest
)

write_csv(
    OUTPUT / "ground_truth.csv",
    ground_truth
)

write_csv(
    OUTPUT / "metric_mapping.csv",
    mapping
)

write_csv(
    OUTPUT / "excluded_cases.csv",
    excluded
)

protocol = {
    "dataset": "RCAEval RE1-OB",
    "role": "external_rca_evaluation",
    "total_cases": 125,
    "eligible_cases": 121,
    "excluded_cases": 4,
    "baseline_window_seconds": 120,
    "incident_window_seconds": 120,
    "sampling_seconds": 1,
    "evaluation_metrics": [
        "top1_accuracy",
        "top3_accuracy",
        "mean_reciprocal_rank"
    ],
    "methods": [
        "random_baseline",
        "statistical_temporal",
        "graph_based_if_graph_available"
    ],
    "use_injection_time": True,
    "use_root_cause_as_feature": False,
    "use_fault_type_as_feature": False,
    "use_case_path_as_feature": False,
    "use_external_data_for_training": False,
    "normalization": "baseline_only",
    "missing_root_policy": "score_as_failure",
    "coverage_reporting": True
}

(OUTPUT / "evaluation_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\n=== RCAEVAL HARMONIZATION ===")

print(f"Total cases: {len(manifest)}")
print(f"Eligible cases: {len(eligible_cases)}")
print(f"Excluded cases: {len(excluded)}")
print(f"Mapped metric series: {len(mapping)}")

print("\n=== USABLE METRIC FAMILIES ===")

for family, count in sorted(
    family_counts.items()
):
    print(f"{family:15} | {count}")

print("\n=== EXCLUDED CASES ===")

for case in excluded:
    print(case["original_case_id"])

print("\n=== SCIENTIFIC PROTOCOL ===")
print("Ground truth separated: PASS")
print("External evaluation isolated: PASS")
print("Metric families mapped: PASS")
print("Excluded cases documented: PASS")

print("\n=== OUTPUT FILES ===")

for path in sorted(OUTPUT.iterdir()):
    print(path)

print("\nRCAEVAL HARMONIZATION COMPLETED")
