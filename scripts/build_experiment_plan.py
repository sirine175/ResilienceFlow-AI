import csv
import json
import random

from collections import Counter
from pathlib import Path


OUTPUT = Path("config")
OUTPUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = {
    "S01": ("normal", []),
    "S02": ("traffic_burst", []),
    "S03": ("latency", [
        "account", "customer", "auth"
    ]),
    "S04": ("memory_leak", [
        "account", "customer", "payment"
    ]),
    "S05": ("cpu_saturation", [
        "account", "customer", "payment"
    ]),
    "S06": ("dependency_failure", [
        "account", "customer", "auth"
    ])
}

PROGRESSIVE = {"S03", "S04", "S05"}

SPLITS = {
    "train": 12,
    "validation": 4,
    "test": 4
}

plan = []

for scenario, (mode, targets) in SCENARIOS.items():

    index = 0

    for split, count in SPLITS.items():

        for repetition in range(count):

            index += 1

            seed = (
                10000
                + int(scenario[1:]) * 100
                + index
            )

            rng = random.Random(seed)

            target = (
                targets[(index - 1) % len(targets)]
                if targets else None
            )

            normal_rate = rng.choice([2, 3, 4])

            burst_rate = normal_rate

            if scenario == "S02":

                burst_options = {
                    "train": [24, 32],
                    "validation": [36],
                    "test": [40]
                }

                burst_rate = burst_options[split][
                    repetition % len(burst_options[split])
                ]

            intensity = None

            if scenario in PROGRESSIVE:

                intensity_options = {
                    "train": [0.75, 0.90],
                    "validation": [0.85],
                    "test": [1.0]
                }

                intensity = intensity_options[split][
                    repetition % len(intensity_options[split])
                ]

                baseline = 300

                duration_options = {
                    "train": [540, 600],
                    "validation": [570],
                    "test": [660]
                }

            else:

                baseline = 120

                duration_options = {
                    "train": [120, 180],
                    "validation": [150],
                    "test": [210, 240]
                }

                if scenario == "S06":
                    intensity = 1.0

            incident = duration_options[split][
                (repetition // 2) % len(duration_options[split])
            ]

            recovery = 120

            experiment = {
                "experiment_id": f"{scenario}_{index:02d}",
                "scenario": scenario,
                "mode": mode,
                "split": split,
                "seed": seed,
                "target": target,
                "intensity": intensity,
                "normal_rate": normal_rate,
                "burst_rate": burst_rate,
                "baseline_seconds": baseline,
                "incident_seconds": incident,
                "recovery_seconds": recovery,
                "concurrency": 32,
                "expected_duration_seconds": (
                    baseline + incident + recovery
                )
            }

            plan.append(experiment)


random.Random(2027).shuffle(plan)

assert len(plan) == 120

assert len({
    r["experiment_id"] for r in plan
}) == 120

assert len({
    r["seed"] for r in plan
}) == 120

assert Counter(
    r["scenario"] for r in plan
) == {s: 20 for s in SCENARIOS}

assert Counter(
    r["split"] for r in plan
) == {
    "train": 72,
    "validation": 24,
    "test": 24
}

assert all(
    1 <= r["normal_rate"]
    <= r["burst_rate"] <= 50
    for r in plan
)

for scenario in SCENARIOS:

    rows = [
        r for r in plan
        if r["scenario"] == scenario
    ]

    assert Counter(
        r["split"] for r in rows
    ) == SPLITS

    for parameter in [
        "incident_seconds",
        "intensity",
        "burst_rate"
    ]:

        if parameter == "intensity":
            if scenario not in PROGRESSIVE:
                continue

        if parameter == "burst_rate":
            if scenario != "S02":
                continue

        train = {
            r[parameter] for r in rows
            if r["split"] == "train"
        }

        validation = {
            r[parameter] for r in rows
            if r["split"] == "validation"
        }

        test = {
            r[parameter] for r in rows
            if r["split"] == "test"
        }

        assert train.isdisjoint(validation)
        assert train.isdisjoint(test)
        assert validation.isdisjoint(test)


json_path = OUTPUT / "experiment_plan.json"

json_path.write_text(
    json.dumps(plan, indent=2),
    encoding="utf-8"
)

csv_path = OUTPUT / "experiment_plan.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(plan[0].keys())
    )

    writer.writeheader()
    writer.writerows(plan)


duration = sum(
    r["expected_duration_seconds"]
    for r in plan
)

estimated_rows = sum(
    r["expected_duration_seconds"] // 10 * 6
    for r in plan
)

print("\n=== EXPERIMENT PLAN SUMMARY ===")
print(f"Total experiments: {len(plan)}")

for scenario in SCENARIOS:

    rows = [
        r for r in plan
        if r["scenario"] == scenario
    ]

    print(
        f"{scenario}: {len(rows)} runs | "
        f"train=12 | validation=4 | test=4"
    )

print("\n=== DATASET SPLIT ===")

for split in SPLITS:

    count = sum(
        r["split"] == split
        for r in plan
    )

    print(f"{split}: {count}")

print("\n=== ESTIMATED COST ===")
print(f"Sequential hours: {duration / 3600:.2f}")
print(f"Estimated metric rows: {estimated_rows}")

print("\nUnique experiment IDs: PASS")
print("Unique seeds: PASS")
print("Balanced scenarios: PASS")
print("Balanced splits: PASS")
print("Held-out parameters: PASS")

print(f"\nJSON: {json_path}")
print(f"CSV: {csv_path}")

print("EXPERIMENT PLAN VALIDATED")
