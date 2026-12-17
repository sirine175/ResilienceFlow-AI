import argparse
import csv
import json
import math
import statistics

from datetime import datetime, timezone
from pathlib import Path

import httpx


PROMETHEUS = "http://127.0.0.1:9090"

EXPERIMENTS = Path("data/raw/experiments")

SERVICES = [
    "auth",
    "customer",
    "account",
    "payment",
    "transfer",
    "notification"
]

STEP = 10

QUERIES = json.loads(
    Path("monitoring/queries.json").read_text(
        encoding="utf-8-sig"
    )
)


def collect_run(folder):

    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata["status"] != "completed":
        raise ValueError("Experiment is incomplete")

    with (folder / "requests.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        request_count = sum(
            1 for _ in csv.DictReader(f)
        )

    assert request_count == metadata["request_count"], (
        "Request count mismatch"
    )

    start = math.ceil(
        metadata["phases"][0]["start_epoch"] / STEP
    ) * STEP

    end = math.floor(
        metadata["end_epoch"] / STEP
    ) * STEP

    if end < start:
        raise ValueError("Invalid experiment duration")

    timestamps = list(range(start, end + 1, STEP))

    rows = {}

    for timestamp in timestamps:

        for service in SERVICES:

            rows[(timestamp, service)] = {
                "run_id": metadata["run_id"],
                "timestamp": datetime.fromtimestamp(
                    timestamp, timezone.utc
                ).isoformat(),
                "epoch": timestamp,
                "service": service,
                **{metric: None for metric in QUERIES}
            }

    print(f"\n=== COLLECTING {metadata['run_id']} ===")
    print(f"Verified requests: {request_count}")
    print(f"Time points: {len(timestamps)}")
    print(f"Expected rows: {len(rows)}")

    coverage = {}

    with httpx.Client(
        timeout=30,
        trust_env=False
    ) as client:

        for metric, query in QUERIES.items():

            response = client.get(
                f"{PROMETHEUS}/api/v1/query_range",
                params={
                    "query": query,
                    "start": start,
                    "end": end,
                    "step": STEP
                }
            )

            response.raise_for_status()

            payload = response.json()

            if payload["status"] != "success":
                raise RuntimeError(payload)

            for series in payload["data"]["result"]:

                service = series["metric"].get(
                    "target_service"
                )

                if service not in SERVICES:
                    continue

                for timestamp, value in series["values"]:

                    key = (int(timestamp), service)
                    value = float(value)

                    if key not in rows:
                        continue

                    if not math.isfinite(value):
                        continue

                    if rows[key][metric] is not None:
                        raise ValueError(
                            f"Duplicate series: {metric}, {key}"
                        )

                    rows[key][metric] = value

            available = sum(
                row[metric] is not None
                for row in rows.values()
            )

            coverage[metric] = {
                "available": available,
                "expected": len(rows),
                "coverage_percent": round(
                    100 * available / len(rows), 2
                )
            }

            print(
                f"{metric:25} | "
                f"{available}/{len(rows)} | "
                f"{coverage[metric]['coverage_percent']}%"
            )

    output = folder / "metrics.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "timestamp",
                "epoch",
                "service",
                *QUERIES.keys()
            ]
        )

        writer.writeheader()
        writer.writerows(rows.values())

    quality = {
        "run_id": metadata["run_id"],
        "step_seconds": STEP,
        "time_points": len(timestamps),
        "total_rows": len(rows),
        "coverage": coverage
    }

    resource_metric = {
        "S04": "memory_mb",
        "S05": "cpu_percent"
    }.get(metadata["scenario"])

    target = metadata.get("root_cause")

    if resource_metric and target:

        print("\n=== RESOURCE VALIDATION ===")
        print(f"Target: {target}")
        print(f"Metric: {resource_metric}")

        resource_summary = {}

        for phase in metadata["phases"]:

            values = [
                row[resource_metric]
                for row in rows.values()
                if row["service"] == target
                and phase["start_epoch"]
                <= row["epoch"]
                < phase["end_epoch"]
                and row[resource_metric] is not None
            ]

            if values:

                summary = {
                    "samples": len(values),
                    "mean": round(
                        statistics.mean(values), 3
                    ),
                    "median": round(
                        statistics.median(values), 3
                    ),
                    "min": round(min(values), 3),
                    "max": round(max(values), 3)
                }

                resource_summary[phase["phase"]] = summary

                print(
                    f"{phase['phase']:10} | "
                    f"samples={summary['samples']} | "
                    f"mean={summary['mean']} | "
                    f"max={summary['max']}"
                )

        quality["resource_validation"] = {
            "target": target,
            "metric": resource_metric,
            "phases": resource_summary
        }

    with (folder / "quality.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(quality, f, indent=2)

    print("\n=== COLLECTION SUMMARY ===")
    print(f"Services: {len(SERVICES)}")
    print(f"Metrics: {len(QUERIES)}")
    print(f"Rows: {len(rows)}")
    print(f"Output: {output}")
    print("METRICS COLLECTION COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        default=None
    )

    args = parser.parse_args()

    if args.run_id:

        collect_run(
            EXPERIMENTS / args.run_id
        )

    else:

        for folder in sorted(EXPERIMENTS.iterdir()):

            if not (folder / "metadata.json").exists():
                continue

            metadata = json.loads(
                (folder / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )

            if metadata["status"] == "completed":
                collect_run(folder)
