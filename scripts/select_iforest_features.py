from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/ml_readiness")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

SERVICES = [
    "account",
    "auth",
    "customer",
    "notification",
    "payment",
    "transfer"
]

CORE_METRICS = [
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "request_throughput",
    "error_rate_percent"
]

STATISTICS = [
    "mean", "std", "min",
    "max", "delta", "slope"
]

MIN_COMPLETENESS = 0.80

print("=== ISOLATION FOREST FEATURE SELECTION ===")

# 1. Load training data only

with open(
    OUT / "iforest_reference_report.json",
    encoding="utf-8"
) as f:
    reference_report = json.load(f)

assert reference_report["status"] == "passed"

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

main_keys = pd.read_parquet(
    OUT / "iforest_train_reference_keys.parquet"
)

strict_keys = pd.read_parquet(
    OUT / "iforest_train_strict_reference_keys.parquet"
)

for frame in [X, main_keys, strict_keys]:
    assert not frame.duplicated(KEYS).any()

assert X["run_id"].nunique() == 72
assert len(X) == 27234
assert len(main_keys) == 4958
assert len(strict_keys) == 1296

assert set(
    strict_keys[KEYS].itertuples(index=False, name=None)
).issubset(
    set(main_keys[KEYS].itertuples(index=False, name=None))
)

# 2. Join references with features

def load_references(keys):

    merged = keys[KEYS].merge(
        X,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert merged["_merge"].eq("both").all()

    return merged.drop(columns="_merge")


main = load_references(main_keys)
strict = load_references(strict_keys)

assert set(main["service"]) == set(SERVICES)
assert set(strict["service"]) == set(SERVICES)

audit_rows = []

manifest = {
    "status": "pending",
    "partition": "train",
    "window_seconds": 60,
    "minimum_completeness": MIN_COMPLETENESS,
    "minimum_unique_values": 2,
    "common_features_for_both_cohorts": True,
    "services": {},
    "validation_accessed": False,
    "test_accessed": False,
    "model_trained": False
}

# 3. Select features independently for each service

for service in SERVICES:

    print(f"\n{'=' * 60}")
    print(f"SERVICE: {service.upper()}")
    print("=" * 60)

    a = main[main["service"].eq(service)]
    b = strict[strict["service"].eq(service)]

    metrics = CORE_METRICS.copy()

    if service in ["payment", "transfer"]:
        metrics.append("transaction_throughput")

    candidates = []

    for metric in metrics:

        candidates.append(metric)

        for stat in STATISTICS:
            candidates.append(
                f"{metric}_60s_{stat}"
            )

    missing_columns = [
        c for c in candidates
        if c not in X.columns
    ]

    assert not missing_columns, missing_columns

    selected = []
    excluded = []

    for col in candidates:

        main_values = a[col]
        strict_values = b[col]

        main_completeness = float(
            main_values.notna().mean()
        )

        strict_completeness = float(
            strict_values.notna().mean()
        )

        main_unique = int(
            main_values.nunique(dropna=True)
        )

        strict_unique = int(
            strict_values.nunique(dropna=True)
        )

        assert not np.isinf(
            main_values.to_numpy(
                dtype=float, na_value=np.nan
            )
        ).any()

        assert not np.isinf(
            strict_values.to_numpy(
                dtype=float, na_value=np.nan
            )
        ).any()

        reasons = []

        if main_completeness < MIN_COMPLETENESS:
            reasons.append("main_missingness")

        if strict_completeness < MIN_COMPLETENESS:
            reasons.append("strict_missingness")

        if main_unique < 2:
            reasons.append("main_constant")

        if strict_unique < 2:
            reasons.append("strict_constant")

        keep = len(reasons) == 0

        if keep:
            selected.append(col)
        else:
            excluded.append(col)

        audit_rows.append({
            "service": service,
            "feature": col,
            "main_completeness": main_completeness,
            "strict_completeness": strict_completeness,
            "main_unique_values": main_unique,
            "strict_unique_values": strict_unique,
            "selected": keep,
            "reason": "|".join(reasons) if reasons else "accepted"
        })

    # 4. Validate the selected feature set

    assert len(selected) >= 3

    assert len(selected) == len(set(selected))

    if service not in ["payment", "transfer"]:

        assert not any(
            c.startswith("transaction_throughput")
            for c in selected
        )

    manifest["services"][service] = {
        "main_reference_rows": int(len(a)),
        "strict_reference_rows": int(len(b)),
        "main_reference_runs": int(a["run_id"].nunique()),
        "strict_reference_runs": int(b["run_id"].nunique()),
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "selected_features": selected,
        "excluded_features": excluded
    }

    print("Main reference rows:", len(a))
    print("Strict reference rows:", len(b))
    print("Candidate features:", len(candidates))
    print("Selected features:", len(selected))
    print("Excluded features:", len(excluded))

    print("\nSelected features:")
    for feature in selected:
        print(" +", feature)

    print("\nExcluded features:")
    for feature in excluded:
        print(" -", feature)

# 5. Export feature selection evidence

audit = pd.DataFrame(audit_rows)

assert len(manifest["services"]) == 6

manifest["status"] = "passed"

audit.to_csv(
    OUT / "iforest_feature_selection.csv",
    index=False
)

with open(
    OUT / "iforest_feature_manifest.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(manifest, f, indent=2)

# 6. Final summary

print("\n=== FINAL FEATURE SELECTION SUMMARY ===")

summary = pd.DataFrame([
    {
        "service": service,
        "candidates": info["candidate_count"],
        "selected": info["selected_count"],
        "excluded": info["excluded_count"]
    }
    for service, info in manifest["services"].items()
])

print(summary.to_string(index=False))

print("\nValidation accessed: False")
print("Test accessed: False")
print("Model trained: False")

print("\n=== OUTPUT FILES ===")
print(OUT / "iforest_feature_selection.csv")
print(OUT / "iforest_feature_manifest.json")

print("\nISOLATION FOREST FEATURE SELECTION: PASS")
