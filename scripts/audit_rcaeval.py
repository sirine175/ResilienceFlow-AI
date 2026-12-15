import csv
import json
import math

from collections import Counter
from pathlib import Path


ROOT = Path("results/validation/rcaeval")
INVENTORY = ROOT / "case_inventory.csv"

WINDOW = 120
MIN_TIME_COVERAGE = 0.90
MIN_METRIC_COVERAGE = 0.80


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def is_true(value):
    return str(value).lower() == "true"


inventory = read_csv(INVENTORY)

reports = []
metric_reports = []

print("\n=== RCAEVAL NUMERIC AUDIT ===")

for index, case in enumerate(inventory, 1):

    path = Path(case["data_path"])
    injection = float(case["inject_time"])

    before_count = 0
    after_count = 0

    timestamps = []

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        time_column = next(
            c for c in reader.fieldnames
            if c.strip().lower() == "time"
        )

        metrics = [
            c for c in reader.fieldnames
            if c != time_column
            and c.strip()
            and not c.lower().startswith("unnamed:")
        ]

        stats = {
            c: {
                "valid": 0,
                "missing": 0,
                "invalid": 0,
                "non_finite": 0,
                "min": math.inf,
                "max": -math.inf,
                "before": 0,
                "after": 0
            }
            for c in metrics
        }

        for row in reader:

            try:
                t = float(row[time_column])

                if not math.isfinite(t):
                    continue

            except (ValueError, TypeError):
                continue

            timestamps.append(t)

            before = (
                injection - WINDOW <= t < injection
            )

            after = (
                injection <= t < injection + WINDOW
            )

            before_count += int(before)
            after_count += int(after)

            for metric in metrics:

                s = stats[metric]
                raw = row.get(metric)

                if raw is None or not raw.strip():
                    s["missing"] += 1
                    continue

                try:
                    value = float(raw)

                except ValueError:
                    s["invalid"] += 1
                    continue

                if not math.isfinite(value):
                    s["non_finite"] += 1
                    continue

                s["valid"] += 1

                s["min"] = min(s["min"], value)
                s["max"] = max(s["max"], value)

                s["before"] += int(before)
                s["after"] += int(after)

    usable = []

    candidate_services = {
        metric.rsplit("_", 1)[0]
        for metric in metrics
        if metric.endswith(("_cpu", "_mem"))
    }

    constant_count = 0

    for metric, s in stats.items():

        constant = (
            s["valid"] > 0
            and s["min"] == s["max"]
        )

        constant_count += int(constant)

        before_coverage = (
            s["before"] / before_count
            if before_count else 0
        )

        after_coverage = (
            s["after"] / after_count
            if after_count else 0
        )

        usable_metric = (
            not constant
            and s["valid"] > 0
            and before_coverage >= MIN_METRIC_COVERAGE
            and after_coverage >= MIN_METRIC_COVERAGE
        )

        if usable_metric:
            usable.append(metric)

        metric_reports.append({
            "case_id": case["case_id"],
            "metric": metric,
            "valid": s["valid"],
            "missing": s["missing"],
            "invalid": s["invalid"],
            "non_finite": s["non_finite"],
            "constant": constant,
            "baseline_coverage": round(
                before_coverage, 4
            ),
            "incident_coverage": round(
                after_coverage, 4
            ),
            "usable": usable_metric
        })

    unique_before = len({
        t for t in timestamps
        if injection - WINDOW <= t < injection
    })

    unique_after = len({
        t for t in timestamps
        if injection <= t < injection + WINDOW
    })

    temporal_valid = (
        is_true(case["valid_injection"])
        and int(case["invalid_rows"]) == 0
        and int(case["invalid_timestamps"]) == 0
        and int(case["non_increasing_steps"]) == 0
    )

    windows_valid = (
        unique_before >= WINDOW * MIN_TIME_COVERAGE
        and unique_after >= WINDOW * MIN_TIME_COVERAGE
    )

    scoreable_services = {
        service for service in candidate_services
        if any(
            metric.startswith(service + "_")
            for metric in usable
        )
    }

    eligible = (
        temporal_valid
        and windows_valid
        and len(scoreable_services) >= 2
    )

    # Ground truth is used only for coverage reporting.
    root_present = (
        case["root_cause_service"]
        in scoreable_services
    )

    report = {
        "case_id": case["case_id"],
        "fault_type": case["fault_type"],
        "root_cause_service": case["root_cause_service"],
        "temporal_valid": temporal_valid,
        "windows_valid": windows_valid,
        "baseline_samples": unique_before,
        "incident_samples": unique_after,
        "total_metrics": len(metrics),
        "usable_metrics": len(usable),
        "constant_metrics": constant_count,
        "missing_values": sum(
            s["missing"] for s in stats.values()
        ),
        "invalid_values": sum(
            s["invalid"] for s in stats.values()
        ),
        "non_finite_values": sum(
            s["non_finite"] for s in stats.values()
        ),
        "candidate_services": sorted(
            candidate_services
        ),
        "scoreable_services": sorted(
            scoreable_services
        ),
        "root_scoreable": root_present,
        "eligible_for_rca": eligible
    }

    reports.append(report)

    if index % 25 == 0:
        print(
            f"Audited: {index}/{len(inventory)}",
            flush=True
        )


print("\n=== NUMERIC QUALITY ===")

for key in [
    "missing_values",
    "invalid_values",
    "non_finite_values",
    "constant_metrics",
    "usable_metrics"
]:
    print(
        f"{key}:",
        sum(r[key] for r in reports)
    )


print("\n=== RCA EVALUATION READINESS ===")

eligible = [
    r for r in reports
    if r["eligible_for_rca"]
]

print(f"Total cases: {len(reports)}")

print(
    "Valid temporal windows:",
    sum(r["windows_valid"] for r in reports)
)

print(
    "Eligible RCA cases:",
    len(eligible)
)

print(
    "Root cause scoreable:",
    sum(r["root_scoreable"] for r in eligible),
    "/",
    len(eligible)
)

print("\nEligible cases by fault:")

for fault, count in sorted(
    Counter(
        r["fault_type"] for r in eligible
    ).items()
):
    print(f"{fault}: {count}")


print("\n=== DISCOVERED CANDIDATE SERVICES ===")

services = sorted({
    service
    for r in reports
    for service in r["candidate_services"]
})

for service in services:
    print(service)

print("\n=== CASES NEEDING REVIEW ===")

for r in reports:

    if not r["eligible_for_rca"]:

        print(
            r["case_id"],
            "| temporal:", r["temporal_valid"],
            "| windows:", r["windows_valid"],
            "| usable metrics:", r["usable_metrics"],
            "| samples:",
            r["baseline_samples"],
            r["incident_samples"]
        )


output = ROOT / "numeric_audit.json"

output.write_text(
    json.dumps(reports, indent=2),
    encoding="utf-8"
)

metric_output = ROOT / "metric_quality.csv"

with metric_output.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(metric_reports[0].keys())
    )

    writer.writeheader()
    writer.writerows(metric_reports)


print("\n=== EXPORT SUMMARY ===")
print(output)
print(metric_output)

print("\nRCAEVAL NUMERIC AUDIT COMPLETED")
