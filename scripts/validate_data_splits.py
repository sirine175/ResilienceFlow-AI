import json
from pathlib import Path

import pandas as pd


ROOT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

KEYS = ["run_id", "epoch", "service"]

plan = pd.read_csv("config/experiment_plan.csv")
inventory = pd.read_csv(ROOT / "experiment_inventory.csv")

features = pd.read_parquet(
    ROOT / "features_train.parquet"
)

targets = pd.read_parquet(
    ROOT / "prediction_labels_train.parquet"
)

manifest = json.loads(
    (ROOT / "feature_manifest.json").read_text(
        encoding="utf-8"
    )
)

print("\n=== DATA SPLIT VALIDATION ===")

assert len(plan) == 120
assert plan["experiment_id"].is_unique
assert inventory["experiment_id"].is_unique

expected = {
    "train": 72,
    "validation": 24,
    "test": 24
}

splits = {}

for split, count in expected.items():

    planned = set(
        plan.loc[
            plan["split"] == split,
            "experiment_id"
        ]
    )

    available = set(
        inventory.loc[
            inventory["split"] == split,
            "experiment_id"
        ]
    )

    assert len(planned) == count
    assert available.issubset(planned)

    splits[split] = planned

    print(
        f"{split:12} | "
        f"planned={len(planned)} | "
        f"available={len(available)}"
    )

for scenario in [
    "S01", "S02", "S03",
    "S04", "S05", "S06"
]:

    subset = plan[plan["scenario"] == scenario]

    counts = subset["split"].value_counts().to_dict()

    assert counts == {
        "train": 12,
        "validation": 4,
        "test": 4
    }

assert not splits["train"] & splits["validation"]
assert not splits["train"] & splits["test"]
assert not splits["validation"] & splits["test"]

training_ids = set(features["experiment_id"])

assert training_ids.issubset(splits["train"])

assert not training_ids & splits["validation"]
assert not training_ids & splits["test"]

assert training_ids == set(
    targets["experiment_id"]
)

assert not features.duplicated(KEYS).any()
assert not targets.duplicated(KEYS).any()

aligned = features[KEYS].merge(
    targets[KEYS],
    on=KEYS,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

assert aligned["_merge"].eq("both").all()

feature_columns = manifest["feature_columns"]

assert set(feature_columns).issubset(
    features.columns
)

assert not set(feature_columns).intersection(
    targets.columns
)

assert not set(feature_columns).intersection(
    manifest["identifier_columns"]
)

assert not set(feature_columns).intersection(
    manifest["forbidden_columns"]
)

print("\n=== SCIENTIFIC CHECKS ===")

checks = [
    "120 unique planned experiments",
    "72/24/24 split respected",
    "Balanced scenarios per split",
    "No experiment overlap",
    "Training data isolated",
    "Feature/target alignment",
    "No identifiers in ML features",
    "No target columns in ML features"
]

for check in checks:
    print(f"{check}: PASS")

report = {
    "planned_experiments": len(plan),
    "available_experiments": len(inventory),
    "processed_training_experiments": len(training_ids),
    "feature_rows": len(features),
    "feature_count": len(feature_columns),
    "checks": {
        check: True for check in checks
    },
    "validation_and_test_evaluated": False
}

(REPORTS / "split_validation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nDATA SPLIT VALIDATION COMPLETED")
