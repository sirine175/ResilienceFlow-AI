import argparse
import json
import os
import subprocess
import sys
import time

from pathlib import Path

import pandas as pd


ROOT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

KEYS = ["run_id", "epoch", "service"]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "validation", "test"],
    default="train"
)

parser.add_argument(
    "--allow-test",
    action="store_true"
)

args = parser.parse_args()

split = args.split

if split == "test" and not args.allow_test:
    parser.error(
        "Test partition is locked"
    )

env = os.environ.copy()

env["RF_DATA_SPLIT"] = split

env["RF_ALLOW_TEST"] = (
    "1" if args.allow_test else "0"
)

# Limit CPU usage during experimental campaign.

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    env[variable] = "1"


def run_script(filename):

    print(
        f"\n>>> EXECUTING {filename}",
        flush=True
    )

    subprocess.run(
        [sys.executable, "-u", f"scripts/{filename}"],
        env=env,
        check=True
    )


started = time.perf_counter()

print("\n=== RESILIENCEFLOW DATA PIPELINE ===")
print(f"Partition: {split}")

run_script("inventory_banking_data.py")

inventory = pd.read_csv(
    ROOT / "experiment_inventory.csv"
)

plan = pd.read_csv(
    "config/experiment_plan.csv"
)

selected = inventory[
    inventory["split"] == split
]

planned_ids = set(
    plan.loc[
        plan["split"] == split,
        "experiment_id"
    ]
)

if selected.empty:
    raise SystemExit(
        f"No completed {split} experiments"
    )

assert set(
    selected["experiment_id"]
).issubset(planned_ids)

assert selected["experiment_id"].is_unique

for script in [
    "consolidate_banking_data.py",
    "build_temporal_features.py",
    "build_critical_states.py",
    "build_prediction_labels.py"
]:

    run_script(script)


if split == "train":

    run_script("validate_data_splits.py")


features = pd.read_parquet(
    ROOT / f"features_{split}.parquet"
)

targets = pd.read_parquet(
    ROOT / f"prediction_labels_{split}.parquet"
)

manifest_file = (
    "feature_manifest.json"
    if split == "train"
    else f"feature_manifest_{split}.json"
)

manifest = json.loads(
    (ROOT / manifest_file).read_text(
        encoding="utf-8"
    )
)

assert not features.duplicated(KEYS).any()
assert not targets.duplicated(KEYS).any()

assert set(features["experiment_id"]) == set(
    selected["experiment_id"]
)

assert set(features["experiment_id"]).issubset(
    planned_ids
)

alignment = features[KEYS].merge(
    targets[KEYS],
    on=KEYS,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

assert alignment["_merge"].eq("both").all()

assert not set(
    manifest["feature_columns"]
).intersection(targets.columns)

assert not set(
    manifest["feature_columns"]
).intersection(
    manifest["identifier_columns"]
)

assert not set(
    manifest["feature_columns"]
).intersection(
    manifest["forbidden_columns"]
)

if split != "train":

    train_manifest = json.loads(
        (ROOT / "feature_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert (
        manifest["feature_columns"]
        == train_manifest["feature_columns"]
    )

elapsed = round(
    time.perf_counter() - started,
    3
)

report = {
    "status": "completed",
    "partition": split,
    "available_experiments": len(selected),
    "planned_experiments": len(planned_ids),
    "feature_rows": len(features),
    "target_rows": len(targets),
    "feature_count": len(
        manifest["feature_columns"]
    ),
    "elapsed_seconds": elapsed,
    "partition_isolation": True,
    "feature_target_alignment": True,
    "feature_schema_validated": True
}

(REPORTS / f"pipeline_{split}_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== FINAL PIPELINE SUMMARY ===")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nDATA ENGINEERING PIPELINE: PASS")
