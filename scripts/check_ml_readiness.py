import json
import pandas as pd

from pathlib import Path

ROOT = Path("data/processed/banking")

KEYS = ["run_id", "epoch", "service"]

features = pd.read_parquet(
    ROOT / "features_train.parquet"
)

labels = pd.read_parquet(
    ROOT / "labels_train.parquet"
)

manifest = json.loads(
    (ROOT / "feature_manifest.json").read_text(
        encoding="utf-8"
    )
)

data = features.merge(
    labels[KEYS + [
        "phase",
        "scenario",
        "injection_active"
    ]],
    on=KEYS,
    validate="one_to_one"
)

assert len(data) == len(features)

reference = data[
    data["phase"].eq("baseline")
    & data["injection_active"].eq(0)
].copy()

reference_60s = reference[
    reference["cpu_percent_60s_coverage"].ge(0.8)
].copy()

print("\n=== ISOLATION FOREST READINESS ===")

print("Training rows:", len(data))
print("Training experiments:", data["run_id"].nunique())
print("Candidate features:", len(manifest["feature_columns"]))

print("\n=== BASELINE DATA ===")

print("Reference rows:", len(reference))
print("Reference rows with 60s CPU history:", len(reference_60s))
print("Reference experiments:", reference["run_id"].nunique())

print("\n=== REFERENCE DATA BY SERVICE ===")

print(
    reference.groupby("service").agg(
        rows=("epoch", "size"),
        experiments=("run_id", "nunique")
    ).to_string()
)

print("\n=== REFERENCE DATA BY SCENARIO ===")

print(
    reference.groupby("scenario").size().to_string()
)

print("\n=== S01 NORMAL EXPERIMENTS ===")

print(
    reference.loc[
        reference["scenario"].eq("S01"),
        "run_id"
    ].nunique()
)

print("\nNo model fitted.")
print("Validation and test data not loaded.")
print("ISOLATION FOREST READINESS COMPLETED")
