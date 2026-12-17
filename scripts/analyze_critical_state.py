import csv
import json
import statistics
import argparse

from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--run-id", required=True)
args = parser.parse_args()

folder = Path("data/raw/experiments") / args.run_id

metadata = json.loads(
    (folder / "metadata.json").read_text(
        encoding="utf-8-sig"
    )
)

config = json.loads(
    Path("config/scientific_thresholds.json").read_text(
        encoding="utf-8-sig"
    )
)

scenario = metadata["scenario"]
target = metadata["root_cause"]

if scenario not in {"S03", "S04", "S05"}:
    raise ValueError("Progressive scenario required")

if metadata["status"] != "completed":
    raise ValueError("Incomplete experiment")

if metadata.get("split") != "train":
    raise ValueError("Use training runs for calibration")

metric = {
    "S03": "latency_p95_ms",
    "S04": "memory_mb",
    "S05": "cpu_percent"
}[scenario]

with (folder / "metrics.csv").open(
    encoding="utf-8", newline=""
) as f:
    rows = [
        {
            "epoch": int(r["epoch"]),
            "value": (
                float(r[metric])
                if r[metric] else None
            )
        }
        for r in csv.DictReader(f)
        if r["service"] == target
    ]

rows.sort(key=lambda r: r["epoch"])

phases = {
    p["phase"]: p
    for p in metadata["phases"]
}

run_start = phases["baseline"]["start_epoch"]
incident_start = metadata["fault_start_epoch"]
incident_end = metadata["fault_end_epoch"]

baseline_values = [
    r["value"]
    for r in rows
    if run_start + 60 <= r["epoch"]
    < phases["baseline"]["end_epoch"]
    and r["value"] is not None
]

if not baseline_values:
    raise ValueError("No usable baseline")

baseline_median = statistics.median(
    baseline_values
)

thresholds = config["thresholds"]

if scenario == "S04":
    threshold = (
        baseline_median
        + thresholds["memory_increase_mib"]
    )
else:
    threshold = thresholds[metric]

print("\n=== CRITICAL STATE ANALYSIS ===")
print(f"Run: {metadata['run_id']}")
print(f"Scenario: {scenario}")
print(f"Target: {target}")
print(f"Metric: {metric}")
print(f"Baseline median: {baseline_median:.3f}")
print(f"Critical threshold: {threshold:.3f}")

summaries = {}

for name, phase in phases.items():

    values = [
        r["value"]
        for r in rows
        if phase["start_epoch"]
        <= r["epoch"]
        < phase["end_epoch"]
        and r["value"] is not None
    ]

    if values:

        summaries[name] = {
            "mean": statistics.mean(values),
            "max": max(values),
            "median": statistics.median(values)
        }

        print(
            f"{name:10} | "
            f"mean={statistics.mean(values):.3f} | "
            f"max={max(values):.3f}"
        )

step = config["sampling_seconds"]
required = config["consecutive_samples"]

streak = []
events = []

for row in rows:

    value = row["value"]
    epoch = row["epoch"]

    if epoch < run_start + 60:
        streak = []
        continue

    if value is None or value < threshold:
        streak = []
        continue

    if streak and epoch - streak[-1] != step:
        streak = []

    streak.append(epoch)

    if len(streak) == required:
        events.append({
            "onset_epoch": streak[0],
            "confirmation_epoch": streak[-1]
        })

baseline_events = [
    e for e in events
    if e["onset_epoch"] < incident_start
]

incident_events = [
    e for e in events
    if incident_start <= e["onset_epoch"]
    and e["confirmation_epoch"] < incident_end
]

print(f"\nBaseline critical events: {len(baseline_events)}")
print(f"Incident critical events: {len(incident_events)}")

prediction_summary = {}

if incident_events and not baseline_events:

    event = incident_events[0]
    onset = event["onset_epoch"]

    print(
        "First critical onset after injection: "
        f"{onset - incident_start:.1f}s"
    )

    print("\n=== PREDICTION POTENTIAL ===")

    for horizon in config["prediction_horizons_seconds"]:

        candidates = [
            r for r in rows
            if r["value"] is not None
            and r["epoch"] >= run_start + 60
            and 0 < onset - r["epoch"] <= horizon
        ]

        post_injection = [
            r for r in candidates
            if r["epoch"] >= incident_start
        ]

        prediction_summary[str(horizon)] = {
            "candidate_positive_rows": len(candidates),
            "post_injection_rows": len(post_injection)
        }

        print(
            f"Horizon {horizon // 60} min | "
            f"Candidates={len(candidates)} | "
            f"After injection={len(post_injection)}"
        )

    status = "CRITICAL EVENT DETECTED"

else:

    status = "CRITICAL EVENT NEEDS REVIEW"

report = {
    "run_id": metadata["run_id"],
    "scenario": scenario,
    "target": target,
    "metric": metric,
    "baseline_median": baseline_median,
    "threshold": threshold,
    "phases": summaries,
    "baseline_events": baseline_events,
    "incident_events": incident_events,
    "prediction_potential": prediction_summary,
    "status": status
}

output = (
    Path("results/validation")
    / f"{args.run_id}_critical_analysis.json"
)

output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(f"\nReport: {output}")
print(status)
print("CRITICAL STATE ANALYSIS COMPLETED")
