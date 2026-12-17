import argparse
import csv
import json

from collections import Counter
from pathlib import Path


EXPERIMENTS = Path("data/raw/experiments")

FIELDS = [
    "run_id",
    "epoch",
    "service",
    "phase",
    "scenario",
    "injection_active",
    "root_injected_here",
    "root_cause",
    "history_within_run"
]


def label_run(folder):

    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata["status"] != "completed":
        raise ValueError("Incomplete experiment")

    scenario = metadata["scenario"]
    root_cause = metadata.get("root_cause")
    phases = metadata["phases"]

    run_start = phases[0]["start_epoch"]

    fault_start = metadata.get("fault_start_epoch")
    fault_end = metadata.get("fault_end_epoch")

    if scenario not in {"S01", "S02"}:

        if fault_start is None or fault_end is None:
            raise ValueError("Missing fault boundaries")

        if fault_end <= fault_start:
            raise ValueError("Invalid fault boundaries")

    labels = []
    keys = set()

    with (folder / "metrics.csv").open(
        encoding="utf-8", newline=""
    ) as f:

        for row in csv.DictReader(f):

            epoch = float(row["epoch"])
            service = row["service"]

            key = (row["run_id"], epoch, service)

            if key in keys:
                raise ValueError(f"Duplicate row: {key}")

            keys.add(key)

            if row["run_id"] != metadata["run_id"]:
                raise ValueError("Run ID mismatch")

            phase = "transition"

            for record in phases:

                if (
                    record["start_epoch"]
                    <= epoch
                    < record["end_epoch"]
                ):
                    phase = record["phase"]
                    break

            if scenario == "S01":

                active = False

            elif scenario == "S02":

                burst = next(
                    p for p in phases
                    if p["phase"] == "incident"
                )

                active = (
                    burst["start_epoch"]
                    <= epoch
                    < burst.get(
                        "traffic_end_epoch",
                        burst["end_epoch"]
                    )
                )

            else:

                active = (
                    fault_start <= epoch < fault_end
                )

            root_here = int(
                active and service == root_cause
            )

            labels.append({
                "run_id": row["run_id"],
                "epoch": row["epoch"],
                "service": service,
                "phase": phase,
                "scenario": scenario,
                "injection_active": int(active),
                "root_injected_here": root_here,
                "root_cause": (
                    root_cause or "global_traffic"
                    if active else ""
                ),
                "history_within_run": int(
                    epoch - run_start >= 60
                )
            })

    output = folder / "labels.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(labels)

    phase_counts = Counter(
        r["phase"] for r in labels
    )

    active_count = sum(
        r["injection_active"] for r in labels
    )

    root_count = sum(
        r["root_injected_here"] for r in labels
    )

    print(f"\n=== LABEL SUMMARY ===")
    print(f"Run: {metadata['run_id']}")
    print(f"Scenario: {scenario}")
    print(f"Root cause: {root_cause}")
    print(f"Total labels: {len(labels)}")
    print(f"Injection-active rows: {active_count}")
    print(f"Injection-inactive rows: {len(labels)-active_count}")
    print(f"Root injection rows: {root_count}")

    for phase, count in phase_counts.items():
        print(f"{phase}: {count} rows")

    print(f"Output: {output}")
    print("LABELLING COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id", default=None
    )

    args = parser.parse_args()

    if args.run_id:

        label_run(
            EXPERIMENTS / args.run_id
        )

    else:

        for folder in sorted(EXPERIMENTS.iterdir()):

            if (folder / "metrics.csv").exists():
                label_run(folder)
