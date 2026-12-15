import csv
import json
import math
import statistics

from collections import Counter
from pathlib import Path


ROOT = Path("data/external/rcaeval/RE1-OB")
OUTPUT = Path("results/validation/rcaeval")

OUTPUT.mkdir(parents=True, exist_ok=True)

files = sorted(ROOT.rglob("data.csv"))

if not files:
    raise RuntimeError("No RCAEval data found")

inventory = []
all_metrics = set()
common_metrics = None

print("\n=== RCAEVAL DATASET EXPLORATION ===")
print(f"Cases discovered: {len(files)}")

for index, path in enumerate(files, 1):

    case_folder = path.parent

    service, fault = (
        case_folder.parent.name.rsplit("_", 1)
    )

    repetition = case_folder.name

    case_id = f"{service}_{fault}_{repetition}"

    injection_file = case_folder / "inject_time.txt"

    injection_time = float(
        injection_file.read_text(
            encoding="utf-8-sig"
        ).strip()
    )

    if not math.isfinite(injection_time):
        raise ValueError(f"Invalid injection: {case_id}")

    timestamps = []
    invalid_timestamps = 0
    invalid_rows = 0
    total_rows = 0

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.reader(f)
        columns = next(reader)

        time_index = next(
            (
                i for i, col in enumerate(columns)
                if col.strip().lower() == "time"
            ),
            None
        )

        if time_index is None:
            raise ValueError(
                f"Time column not found: {case_id}"
            )

        metric_columns = {
            col for i, col in enumerate(columns)
            if i != time_index
            and not col.lower().startswith("unnamed:")
            and col.strip()
        }

        for row in reader:

            total_rows += 1

            if len(row) != len(columns):
                invalid_rows += 1
                continue

            try:
                timestamp = float(row[time_index])

                if not math.isfinite(timestamp):
                    raise ValueError("Invalid timestamp")

                timestamps.append(timestamp)

            except ValueError:
                invalid_timestamps += 1

    if not timestamps:
        raise ValueError(f"No valid timestamps: {case_id}")

    all_metrics.update(metric_columns)

    if common_metrics is None:
        common_metrics = set(metric_columns)
    else:
        common_metrics.intersection_update(metric_columns)

    differences = [
        b - a
        for a, b in zip(timestamps, timestamps[1:])
    ]

    positive_steps = [
        d for d in differences if d > 0
    ]

    median_step = (
        statistics.median(positive_steps)
        if positive_steps else None
    )

    before = sum(
        t < injection_time for t in timestamps
    )

    after = sum(
        t >= injection_time for t in timestamps
    )

    record = {
        "case_id": case_id,
        "root_cause_service": service,
        "fault_type": fault,
        "repetition": repetition,
        "rows": total_rows,
        "metric_count": len(metric_columns),
        "inject_time": injection_time,
        "start_epoch": min(timestamps),
        "end_epoch": max(timestamps),
        "duration_minutes": round(
            (max(timestamps) - min(timestamps)) / 60, 3
        ),
        "median_step_seconds": median_step,
        "before_injection": before,
        "after_injection": after,
        "invalid_rows": invalid_rows,
        "invalid_timestamps": invalid_timestamps,
        "duplicate_timestamps": (
            len(timestamps) - len(set(timestamps))
        ),
        "non_increasing_steps": sum(
            d <= 0 for d in differences
        ),
        "valid_injection": (
            min(timestamps)
            <= injection_time
            < max(timestamps)
        ),
        "root_service_metric_count": sum(
            col.startswith(service + "_")
            for col in metric_columns
        ),
        "data_path": path.as_posix()
    }

    inventory.append(record)

    if index % 25 == 0:
        print(
            f"Processed: {index}/{len(files)}",
            flush=True
        )


print("\n=== ROOT CAUSE SERVICES ===")

service_counts = Counter(
    r["root_cause_service"] for r in inventory
)

for service, count in sorted(service_counts.items()):
    print(f"{service:25} | {count} cases")


print("\n=== FAULT TYPES ===")

fault_counts = Counter(
    r["fault_type"] for r in inventory
)

for fault, count in sorted(fault_counts.items()):
    print(f"{fault:15} | {count} cases")


print("\n=== DATASET DIMENSIONS ===")

print(f"Total cases: {len(inventory)}")
print(f"Unique case IDs: {len(set(r['case_id'] for r in inventory))}")
print(f"Root cause services: {len(service_counts)}")
print(f"Fault types: {len(fault_counts)}")

print(
    "Total temporal rows:",
    sum(r["rows"] for r in inventory)
)

print(f"Distinct metric columns: {len(all_metrics)}")
print(f"Common metric columns: {len(common_metrics)}")

print(
    "Minimum metrics per case:",
    min(r["metric_count"] for r in inventory)
)

print(
    "Maximum metrics per case:",
    max(r["metric_count"] for r in inventory)
)

print(
    "Median duration in minutes:",
    statistics.median(
        r["duration_minutes"] for r in inventory
    )
)

print(
    "Sampling intervals:",
    sorted({
        r["median_step_seconds"]
        for r in inventory
        if r["median_step_seconds"] is not None
    })
)


print("\n=== TEMPORAL QUALITY ===")

valid_cases = [
    r for r in inventory
    if r["valid_injection"]
    and r["before_injection"] > 0
    and r["after_injection"] > 0
    and r["invalid_rows"] == 0
    and r["invalid_timestamps"] == 0
    and r["non_increasing_steps"] == 0
]

print(f"Valid temporal cases: {len(valid_cases)}/{len(inventory)}")

print(
    "Duplicate timestamps:",
    sum(r["duplicate_timestamps"] for r in inventory)
)

print(
    "Cases with root service metrics:",
    sum(
        r["root_service_metric_count"] > 0
        for r in inventory
    )
)

for r in inventory:
    if r not in valid_cases:
        print("CASE NEEDS REVIEW:", r["case_id"])


print("\n=== METRIC EXAMPLES ===")

for metric in sorted(all_metrics)[:25]:
    print(metric)


with (OUTPUT / "case_inventory.csv").open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(inventory[0].keys())
    )

    writer.writeheader()
    writer.writerows(inventory)


summary = {
    "cases": len(inventory),
    "valid_temporal_cases": len(valid_cases),
    "services": dict(service_counts),
    "fault_types": dict(fault_counts),
    "total_rows": sum(r["rows"] for r in inventory),
    "all_metrics": sorted(all_metrics),
    "common_metrics": sorted(common_metrics)
}

(OUTPUT / "dataset_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n=== EXPORT SUMMARY ===")
print(OUTPUT / "case_inventory.csv")
print(OUTPUT / "dataset_summary.json")

print("\nRCAEVAL EXPLORATION COMPLETED")
