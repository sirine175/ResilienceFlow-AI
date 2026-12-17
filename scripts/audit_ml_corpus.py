from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/ml_readiness")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]
IDENTIFIERS = [
    "run_id", "epoch", "service",
    "timestamp", "experiment_id"
]

TARGETS = [
    "critical_next_60s",
    "critical_next_180s",
    "critical_next_300s"
]

feature_reports = []
target_reports = []
reference_reports = []
summary = {}

run_sets = {}
schemas = {}

print("=== SCIENTIFIC ML DATA AUDIT ===")

for split in ["train", "validation"]:

    print(f"\n{'=' * 55}")
    print(f"PARTITION: {split.upper()}")
    print("=" * 55)

    X = pd.read_parquet(
        BASE / f"features_{split}.parquet"
    )

    Y = pd.read_parquet(
        BASE / f"prediction_labels_{split}.parquet"
    )

    L = pd.read_parquet(
        BASE / f"labels_{split}.parquet"
    )

    features = [
        c for c in X.columns
        if c not in IDENTIFIERS
    ]

    assert len(features) == 113, (
        f"Unexpected feature count: {len(features)}"
    )

    assert not X.duplicated(KEYS).any()
    assert not Y.duplicated(KEYS).any()
    assert not L.duplicated(KEYS).any()

    run_sets[split] = set(X["run_id"])
    schemas[split] = features

    expected_runs = 72 if split == "train" else 24
    assert len(run_sets[split]) == expected_runs

    print(f"Experiments: {len(run_sets[split])}")
    print(f"Feature rows: {len(X)}")
    print(f"Target rows: {len(Y)}")
    print(f"Candidate features: {len(features)}")

    # 1. Feature quality
    print("\n--- FEATURE QUALITY ---")

    matrix = X[features].to_numpy(
        dtype=float, na_value=np.nan
    )

    infinite_count = int(np.isinf(matrix).sum())

    missing = X[features].isna().mean() * 100
    unique = X[features].nunique(dropna=True)

    constant = unique[
        unique == 1
    ].index.tolist()

    entirely_missing = unique[
        unique == 0
    ].index.tolist()

    print(f"Infinite values: {infinite_count}")
    print(f"Constant features: {len(constant)}")
    print(f"Entirely missing features: {len(entirely_missing)}")

    assert infinite_count == 0

    print("\nTop 10 features by missing rate:")
    print(missing.sort_values(ascending=False).head(10))

    for col in features:
        feature_reports.append({
            "partition": split,
            "feature": col,
            "missing_percent": float(missing[col]),
            "unique_values": int(unique[col])
        })

    # 2. Feature / target alignment
    merged = X.merge(
        Y[KEYS + TARGETS],
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    assert merged["_merge"].eq("both").all()

    merged = merged.drop(columns="_merge")

    # 3. Prediction label distributions
    print("\n--- PREDICTION TARGETS ---")

    for target in TARGETS:

        y = merged[target]

        positives = int(y.eq(1).sum())
        negatives = int(y.eq(0).sum())
        unknown = int(y.isna().sum())

        assert positives + negatives + unknown == len(y)

        usable = positives + negatives

        positive_rate = (
            100 * positives / usable
            if usable else None
        )

        majority_accuracy = (
            100 * max(positives, negatives) / usable
            if usable else None
        )

        print(f"\n{target}")
        print(f"Positive: {positives}")
        print(f"Negative: {negatives}")
        print(f"Unknown:  {unknown}")
        print(f"Usable:   {usable}")

        if usable:
            print(f"Positive rate: {positive_rate:.2f}%")
            print(
                f"Majority baseline accuracy: "
                f"{majority_accuracy:.2f}%"
            )

        target_reports.append({
            "partition": split,
            "target": target,
            "positive": positives,
            "negative": negatives,
            "unknown": unknown,
            "usable": usable,
            "positive_percent": positive_rate,
            "majority_baseline_accuracy": majority_accuracy
        })

    # 4. Candidate normal reference
    print("\n--- NORMAL REFERENCE CANDIDATES ---")

    annotated = X[KEYS].merge(
        L[KEYS + ["phase", "injection_active"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert annotated["_merge"].eq("both").all()

    reference = annotated[
        annotated["phase"].eq("baseline")
        & annotated["injection_active"].eq(0)
    ]

    reference_counts = reference.groupby(
        "service"
    ).size()

    print(reference_counts.to_string())
    print(f"Total baseline candidates: {len(reference)}")

    for service, count in reference_counts.items():
        reference_reports.append({
            "partition": split,
            "service": service,
            "baseline_candidates": int(count)
        })

    summary[split] = {
        "experiments": len(run_sets[split]),
        "observations": len(X),
        "features": len(features),
        "infinite_values": infinite_count,
        "constant_features": constant,
        "entirely_missing_features": entirely_missing,
        "baseline_candidates": len(reference)
    }

# 5. Partition isolation and schema consistency
print("\n=== CROSS-PARTITION CONTROLS ===")

overlap = run_sets["train"] & run_sets["validation"]

assert len(overlap) == 0
assert schemas["train"] == schemas["validation"]

print("Train/Validation overlap: 0")
print("Feature schemas: IDENTICAL")
print("Test partition: NOT ACCESSED")

# 6. Export audit results
pd.DataFrame(feature_reports).to_csv(
    OUT / "feature_quality.csv", index=False
)

pd.DataFrame(target_reports).to_csv(
    OUT / "target_distribution.csv", index=False
)

pd.DataFrame(reference_reports).to_csv(
    OUT / "normal_reference_counts.csv", index=False
)

summary["partition_isolation"] = True
summary["schema_consistency"] = True
summary["test_accessed"] = False

with open(
    OUT / "ml_corpus_audit.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== OUTPUT FILES ===")

for path in sorted(OUT.glob("*")):
    print(path)

print("\nML CORPUS AUDIT: PASS")
