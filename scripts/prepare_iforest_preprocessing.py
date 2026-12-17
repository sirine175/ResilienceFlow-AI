from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer

BASE = Path("data/processed/banking")
READINESS = Path("results/validation/ml_readiness")

OUT = Path("results/validation/iforest")
MODEL_DIR = Path("models/iforest/preprocessing")

OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

print("=== ISOLATION FOREST PREPROCESSING ===")

# 1. Load validated feature selection

with open(
    READINESS / "iforest_feature_manifest.json",
    encoding="utf-8"
) as f:
    manifest = json.load(f)

assert manifest["status"] == "passed"
assert manifest["partition"] == "train"

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

assert len(X) == 27234
assert X["run_id"].nunique() == 72
assert not X.duplicated(KEYS).any()

# 2. Load reference cohorts

cohorts = {
    "main": "iforest_train_reference_keys.parquet",
    "strict": "iforest_train_strict_reference_keys.parquet"
}

expected_counts = {
    "main": 4958,
    "strict": 1296
}

report_rows = []
median_rows = []
artifacts = {}

summary = {
    "status": "pending",
    "partition": "train",
    "imputation_strategy": "median",
    "scaling": False,
    "validation_accessed": False,
    "test_accessed": False,
    "model_trained": False,
    "configurations": []
}

# 3. Fit one imputer per service and cohort

for cohort, filename in cohorts.items():

    print(f"\n=== COHORT: {cohort.upper()} ===")

    keys = pd.read_parquet(
        READINESS / filename
    )

    assert len(keys) == expected_counts[cohort]
    assert not keys.duplicated(KEYS).any()

    refs = keys[KEYS].merge(
        X,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert refs["_merge"].eq("both").all()

    refs = refs.drop(columns="_merge")

    for service, info in manifest["services"].items():

        features = info["selected_features"]

        service_refs = refs[
            refs["service"].eq(service)
        ].copy()

        assert len(features) == info["selected_count"]

        assert len(service_refs) == info[
            f"{cohort}_reference_rows"
        ]

        raw = service_refs[features].astype(float)

        assert not np.isinf(raw.to_numpy()).any()
        assert raw.notna().any(axis=0).all()

        missing_before = int(
            raw.isna().sum().sum()
        )

        # Fit ONLY on current Train references

        imputer = SimpleImputer(
            strategy="median"
        )

        matrix = imputer.fit_transform(raw)

        # 4. Verify transformed matrix

        assert matrix.shape == (
            len(raw), len(features)
        )

        assert np.isfinite(matrix).all()

        missing_after = int(
            np.isnan(matrix).sum()
        )

        # Verify known values were preserved

        original = raw.to_numpy()
        known = ~np.isnan(original)

        np.testing.assert_array_equal(
            matrix[known],
            original[known]
        )

        # Verify the transformation is reproducible

        np.testing.assert_array_equal(
            matrix,
            imputer.transform(raw)
        )

        # Verify fitted statistics

        np.testing.assert_allclose(
            imputer.statistics_,
            raw.median().to_numpy()
        )

        name = f"{service}_{cohort}_imputer.joblib"

        artifacts[name] = {
            "service": service,
            "cohort": cohort,
            "features": features,
            "imputer": imputer,
            "training_rows": len(raw)
        }

        for feature, median in zip(
            features,
            imputer.statistics_
        ):
            median_rows.append({
                "service": service,
                "cohort": cohort,
                "feature": feature,
                "train_median": float(median)
            })

        row = {
            "service": service,
            "cohort": cohort,
            "rows": int(matrix.shape[0]),
            "features": int(matrix.shape[1]),
            "missing_before": missing_before,
            "missing_after": missing_after,
            "missing_percent_before": (
                100 * missing_before / raw.size
            ),
            "finite_values": True,
            "observed_values_preserved": True,
            "artifact": str(MODEL_DIR / name)
        }

        report_rows.append(row)
        summary["configurations"].append(row)

        print(
            f"{service:14s} | "
            f"shape={matrix.shape} | "
            f"missing={missing_before} -> "
            f"{missing_after}"
        )

# 5. Global controls BEFORE exporting

assert len(artifacts) == 12
assert len(report_rows) == 12

assert all(
    row["missing_after"] == 0
    for row in report_rows
)

# 6. Save fitted preprocessing artifacts

for name, artifact in artifacts.items():

    path = MODEL_DIR / name

    joblib.dump(artifact, path)

    loaded = joblib.load(path)

    assert loaded["features"] == artifact["features"]

    np.testing.assert_array_equal(
        loaded["imputer"].statistics_,
        artifact["imputer"].statistics_
    )

# 7. Export scientific evidence

report = pd.DataFrame(report_rows)

report.to_csv(
    OUT / "preprocessing_report.csv",
    index=False
)

pd.DataFrame(median_rows).to_csv(
    OUT / "preprocessing_medians.csv",
    index=False
)

summary["status"] = "passed"
summary["saved_imputers"] = len(artifacts)

summary["total_missing_before"] = int(
    report["missing_before"].sum()
)

summary["total_missing_after"] = int(
    report["missing_after"].sum()
)

with open(
    OUT / "preprocessing_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

# 8. Final summary

print("\n=== FINAL PREPROCESSING SUMMARY ===")

print(
    report[
        [
            "service", "cohort",
            "rows", "features",
            "missing_before", "missing_after"
        ]
    ].to_string(index=False)
)

print("\nSaved imputers:", len(artifacts))
print("Total missing before:", summary["total_missing_before"])
print("Total missing after:", summary["total_missing_after"])

print("Validation accessed: False")
print("Test accessed: False")
print("Model trained: False")

print("\nISOLATION FOREST PREPROCESSING: PASS")
