import csv
import json
import math
import statistics

from pathlib import Path
from collections import Counter

import httpx


ROOT = Path("data/raw/experiments")

REQUIRED = [
    "metadata.json",
    "requests.csv",
    "metrics.csv",
    "labels.csv",
    "quality.json"
]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)
    index = max(0, math.ceil(p * len(values)) - 1)

    return values[index]


def audit_run(folder):

    for filename in REQUIRED:
        assert (folder / filename).exists(), filename

    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    requests = read_csv(folder / "requests.csv")
    metrics = read_csv(folder / "metrics.csv")
    labels = read_csv(folder / "labels.csv")

    def key(row):
        return (
            row["run_id"],
            float(row["epoch"]),
            row["service"]
        )

    metric_keys = {key(r) for r in metrics}
    label_keys = {key(r) for r in labels}

    assert len(requests) == metadata["request_count"]
    assert len(metric_keys) == len(metrics)
    assert len(label_keys) == len(labels)
    assert metric_keys == label_keys
    assert metadata["status"] == "completed"

    scenario = metadata["scenario"]

    print(f"\n=== AUDIT {scenario} ===")
    print(f"Run: {metadata['run_id']}")
    print(f"Target: {metadata['root_cause']}")
    print(f"Requests: {len(requests)}")
    print(f"Metrics: {len(metrics)}")
    print(f"Labels: {len(labels)}")
    print("Integrity: PASS")

    summaries = {}

    for phase in metadata["phases"]:

        name = phase["phase"]

        rows = [
            r for r in requests
            if r["phase"] == name
        ]

        successful = [
            r for r in rows
            if 200 <= int(r["status_code"]) < 300
        ]

        latency = [
            float(r["latency_ms"])
            for r in successful
            if r["latency_ms"]
        ]

        errors = sum(
            int(r["status_code"]) >= 500
            for r in rows
        )

        client_errors = sum(
            int(r["status_code"]) == 0
            for r in rows
        )

        p95 = percentile(latency, 0.95)

        summaries[name] = {
            "requests": len(rows),
            "success": len(successful),
            "http_5xx": errors,
            "client_errors": client_errors,
            "p95_success_ms": (
                round(p95, 3)
                if p95 is not None else None
            )
        }

        print(
            f"{name:12} | "
            f"requests={len(rows)} | "
            f"success={len(successful)} | "
            f"5xx={errors} | "
            f"client_errors={client_errors} | "
            f"P95={p95} ms"
        )

    if scenario == "S02":

        print("\n--- S02 LATENCY IMPACT ---")

        baseline = summaries["baseline"]["p95_success_ms"]
        incident = summaries["incident"]["p95_success_ms"]

        if baseline and incident is not None:
            print(
                f"Global P95 ratio: "
                f"{incident / baseline:.3f}"
            )

        for service in sorted({
            r["service"] for r in requests
        }):

            values = {}

            for phase in ["baseline", "incident", "recovery"]:

                samples = [
                    float(r["latency_ms"])
                    for r in requests
                    if r["service"] == service
                    and r["phase"] == phase
                    and 200 <= int(r["status_code"]) < 300
                    and r["latency_ms"]
                ]

                values[phase] = percentile(samples, 0.95)

            print(service, values)

    if scenario == "S05":

        target = metadata["root_cause"]

        query = (
            '100 * rate(process_cpu_seconds_total'
            '{target_service="' + target + '"}[30s])'
        )

        start = math.ceil(
            metadata["phases"][0]["start_epoch"] / 10
        ) * 10

        end = math.floor(metadata["end_epoch"] / 10) * 10

        response = httpx.get(
            "http://127.0.0.1:9090/api/v1/query_range",
            params={
                "query": query,
                "start": start,
                "end": end,
                "step": 10
            },
            timeout=30,
            trust_env=False
        )

        response.raise_for_status()

        series = response.json()["data"]["result"]

        samples = [
            (float(t), float(v))
            for item in series
            for t, v in item["values"]
            if math.isfinite(float(v))
        ]

        print("\n--- S05 CPU SHORT WINDOW ---")

        cpu_summary = {}

        for phase in metadata["phases"]:

            values = [
                value for timestamp, value in samples
                if phase["start_epoch"]
                <= timestamp
                < phase["end_epoch"]
            ]

            if values:

                result = {
                    "samples": len(values),
                    "mean": round(statistics.mean(values), 3),
                    "max": round(max(values), 3)
                }

                cpu_summary[phase["phase"]] = result

                print(phase["phase"], result)

        summaries["cpu_30s"] = cpu_summary

    if scenario == "S06":

        print("\n--- S06 ERROR PROPAGATION ---")

        errors = Counter(
            (r["phase"], r["service"])
            for r in requests
            if int(r["status_code"]) >= 500
        )

        for (phase, service), count in sorted(errors.items()):
            print(f"{phase} | {service}: {count}")

        summaries["error_propagation"] = {
            f"{phase}_{service}": count
            for (phase, service), count in errors.items()
        }

    client_errors = Counter(
        r["error"] for r in requests
        if int(r["status_code"]) == 0
    )

    if client_errors:
        print("Client error types:", dict(client_errors))

    return {
        "run_id": metadata["run_id"],
        "scenario": scenario,
        "integrity": "PASS",
        "summaries": summaries,
        "client_errors": dict(client_errors)
    }


reports = []

for folder in sorted(ROOT.iterdir()):

    if not folder.is_dir():
        continue

    if not (folder / "metadata.json").exists():
        continue

    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata["profile"] == "pilot":

        reports.append(audit_run(folder))


assert {
    r["scenario"] for r in reports
} == {"S01", "S02", "S03", "S04", "S05", "S06"}

output = Path("results/validation/pilot_audit.json")
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(reports, indent=2),
    encoding="utf-8"
)

print("\n=== GLOBAL AUDIT ===")
print(f"Experiments audited: {len(reports)}")
print("All six scenarios covered")
print(f"Report: {output}")
print("PILOT AUDIT COMPLETED")
