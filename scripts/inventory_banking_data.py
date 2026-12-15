import csv
import json

from pathlib import Path
from collections import Counter


RAW = Path("data/raw/experiments")
OUTPUT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

REQUIRED_FILES = [
    "metadata.json",
    "metrics.csv",
    "labels.csv",
    "requests.csv",
    "quality.json"
]

inventory = []
skipped = []

seen_experiments = set()

print("\n=== BANKING DATA INVENTORY ===")


for folder in sorted(RAW.iterdir()):

    if not folder.is_dir():
        continue

    metadata_path = folder / "metadata.json"

    if not metadata_path.exists():

        skipped.append({
            "run_id": folder.name,
            "reason": "metadata_not_available"
        })

        continue

    try:

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8-sig"
            )
        )

    except (OSError, json.JSONDecodeError):

        skipped.append({
            "run_id": folder.name,
            "reason": "metadata_not_ready"
        })

        continue

    profile = metadata.get("profile")
    status = metadata.get("status")

    if profile != "full":

        skipped.append({
            "run_id": folder.name,
            "reason": "non_full_profile",
            "profile": profile
        })

        continue

    if status != "completed":

        skipped.append({
            "run_id": folder.name,
            "reason": "experiment_not_completed"
        })

        continue

    missing = [
        name for name in REQUIRED_FILES
        if not (folder / name).is_file()
        or (folder / name).stat().st_size == 0
    ]

    if missing:

        skipped.append({
            "run_id": folder.name,
            "reason": "collection_not_ready",
            "missing_files": missing
        })

        continue

    experiment_id = metadata.get("experiment_id")
    split = metadata.get("split")

    if not experiment_id:
        raise ValueError(
            f"Missing experiment ID: {folder.name}"
        )

    if split not in {
        "train", "validation", "test"
    }:

        raise ValueError(
            f"Invalid split: {folder.name}: {split}"
        )

    if experiment_id in seen_experiments:

        raise ValueError(
            f"Duplicate experiment: {experiment_id}"
        )

    seen_experiments.add(experiment_id)

    inventory.append({
        "run_id": folder.name,
        "experiment_id": experiment_id,
        "scenario": metadata.get("scenario"),
        "split": split,
        "status": status,
        "profile": profile,
        "data_path": folder.as_posix()
    })


if not inventory:

    print("\nNo completed full experiments found")

    print(json.dumps(skipped, indent=2))

    raise SystemExit(1)


print("\n=== COMPLETED EXPERIMENTS ===")

for item in inventory:

    print(
        item["experiment_id"],
        "|", item["scenario"],
        "|", item["split"],
        "|", item["run_id"]
    )


splits = Counter(
    item["split"] for item in inventory
)

scenarios = Counter(
    item["scenario"] for item in inventory
)

print("\n=== CAMPAIGN COVERAGE ===")

print(f"Ready experiments: {len(inventory)}/120")

print(
    f"Coverage: {100 * len(inventory) / 120:.2f}%"
)

print("\n=== SPLIT DISTRIBUTION ===")

for name, expected in [
    ("train", 72),
    ("validation", 24),
    ("test", 24)
]:

    print(f"{name}: {splits[name]}/{expected}")


print("\n=== SCENARIO DISTRIBUTION ===")

for scenario in [
    "S01", "S02", "S03",
    "S04", "S05", "S06"
]:

    print(f"{scenario}: {scenarios[scenario]}/20")


print("\n=== SKIPPED EXPERIMENTS ===")

reasons = Counter(
    item["reason"] for item in skipped
)

for reason, count in sorted(reasons.items()):
    print(f"{reason}: {count}")


inventory_file = (
    OUTPUT / "experiment_inventory.csv"
)

with inventory_file.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(inventory[0].keys())
    )

    writer.writeheader()
    writer.writerows(inventory)


report = {
    "planned_experiments": 120,
    "ready_experiments": len(inventory),
    "coverage_percent": round(
        100 * len(inventory) / 120, 2
    ),
    "splits": dict(splits),
    "scenarios": dict(scenarios),
    "skipped": skipped
}

report_file = REPORTS / "inventory_report.json"

report_file.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)


print("\n=== OUTPUT FILES ===")

print(inventory_file)
print(report_file)

print("\nBANKING DATA INVENTORY COMPLETED")
