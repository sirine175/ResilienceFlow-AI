import argparse
import asyncio
import csv
import json

from pathlib import Path
from collections import Counter

from experiment_runner import run_experiment
from collect_prometheus import collect_run
from label_experiments import label_run


ROOT = Path("data/raw/experiments")
PLAN = Path("config/experiment_plan.json")

FILES = [
    "metadata.json",
    "requests.csv",
    "metrics.csv",
    "labels.csv",
    "quality.json"
]


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_csv(path):
    with path.open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def validate_outputs(folder):

    for name in FILES:

        if not (folder / name).exists():
            return False

    metadata = read_json(folder / "metadata.json")
    quality = read_json(folder / "quality.json")

    requests = read_csv(folder / "requests.csv")
    metrics = read_csv(folder / "metrics.csv")
    labels = read_csv(folder / "labels.csv")

    if metadata["status"] != "completed":
        return False

    if len(requests) != metadata["request_count"]:
        return False

    if not metrics or len(metrics) != len(labels):
        return False

    if quality["total_rows"] != len(metrics):
        return False

    if quality["run_id"] != metadata["run_id"]:
        return False

    def key(row):
        return (
            row["run_id"],
            row["epoch"],
            row["service"]
        )

    metric_keys = {key(r) for r in metrics}
    label_keys = {key(r) for r in labels}

    return (
        len(metric_keys) == len(metrics)
        and len(label_keys) == len(labels)
        and metric_keys == label_keys
        and all(
            r["run_id"] == metadata["run_id"]
            for r in requests + metrics + labels
        )
    )


def find_existing(experiment):

    matches = []

    prefix = (
        f"{experiment['scenario']}_"
        f"{experiment['seed']}_"
    )

    for folder in ROOT.iterdir():

        if not folder.is_dir():
            continue

        path = folder / "metadata.json"

        if not path.exists():

            if folder.name.startswith(prefix):
                raise RuntimeError(
                    f"Interrupted run: {folder}"
                )

            continue

        metadata = read_json(path)

        if metadata.get("profile") != "full":
            continue

        if (
            metadata.get("experiment_id")
            != experiment["experiment_id"]
        ):
            continue

        if metadata.get("planned_config") != experiment:
            raise RuntimeError(
                f"Configuration mismatch: {folder}"
            )

        matches.append((folder, metadata))

    if len(matches) > 1:
        raise RuntimeError("Duplicate experiment runs")

    if not matches:
        return None

    folder, metadata = matches[0]

    if metadata["status"] != "completed":
        raise RuntimeError(
            f"Incomplete experiment: {folder}"
        )

    return folder


def finish_run(folder):

    if not validate_outputs(folder):

        collect_run(folder)
        label_run(folder)

    if not validate_outputs(folder):
        raise RuntimeError(
            f"Output validation failed: {folder}"
        )

    print("DATA INTEGRITY: PASS")


async def execute(experiment, profile="full"):

    run_id = await run_experiment(
        experiment["scenario"],
        experiment["seed"],
        profile,
        experiment=experiment
    )

    folder = ROOT / run_id

    finish_run(folder)

    return folder


async def main(args):

    ROOT.mkdir(parents=True, exist_ok=True)

    plan = read_json(PLAN)

    assert len(plan) == 120

    assert len({
        r["experiment_id"] for r in plan
    }) == 120

    assert len({
        r["seed"] for r in plan
    }) == 120

    assert Counter(
        r["split"] for r in plan
    ) == {
        "train": 72,
        "validation": 24,
        "test": 24
    }

    print("\n=== CAMPAIGN PLAN ===")
    print(f"Planned experiments: {len(plan)}")

    if args.smoke:

        experiment = dict(next(
            e for e in plan
            if e["scenario"] == "S03"
            and e["split"] == "train"
        ))

        experiment.update({
            "experiment_id": "SMOKE_S03",
            "seed": experiment["seed"] + 1000000,
            "split": "smoke",
            "baseline_seconds": 30,
            "incident_seconds": 60,
            "recovery_seconds": 30,
            "expected_duration_seconds": 120
        })

        print("\nRunning smoke test")

        await execute(
            experiment,
            profile="smoke"
        )

        print("\nCAMPAIGN SMOKE TEST PASSED")
        return

    completed = []
    pending = []

    for experiment in plan:

        folder = find_existing(experiment)

        if folder and validate_outputs(folder):
            completed.append(experiment)
        else:
            pending.append((experiment, folder))

    print(f"Completed: {len(completed)}")
    print(f"Pending: {len(pending)}")

    duration = sum(
        e["expected_duration_seconds"]
        for e, folder in pending
        if folder is None
    )

    print(
        f"Remaining nominal hours: "
        f"{duration / 3600:.2f}"
    )

    if not args.execute:

        print("\n=== NEXT EXPERIMENTS ===")

        for experiment, folder in pending[:5]:

            print(
                experiment["experiment_id"],
                experiment["split"],
                experiment["target"]
            )

        print("\nCAMPAIGN DRY RUN PASSED")
        return

    for index, (experiment, folder) in enumerate(
        pending[:args.limit], 1
    ):

        print(
            f"\nCampaign item {index} | "
            f"{experiment['experiment_id']}"
        )

        if folder is not None:

            print("Resuming data collection")
            finish_run(folder)

        else:

            await execute(experiment)

        print(
            "CAMPAIGN PROGRESS:",
            len(completed) + index,
            "/",
            len(plan)
        )

    print("\nCAMPAIGN SESSION COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--execute", action="store_true")

    parser.add_argument(
        "--limit",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if not 1 <= args.limit <= 120:
        parser.error("Limit must be between 1 and 120")

    asyncio.run(main(args))
