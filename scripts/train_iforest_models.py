from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import IsolationForest

BASE = Path("data/processed/banking")
READINESS = Path("results/validation/ml_readiness")
OUT = Path("results/validation/iforest")

PREPROCESSING = Path("models/iforest/preprocessing")
MODEL_DIR = Path("models/iforest/trained")

OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

PARAMETERS = {
    "n_estimators": 200,
    "max_samples": 216,
    "max_features": 1.0,
    "contamination": "auto",
    "bootstrap": False,
    "random_state": 42,
    "n_jobs": 1
}

print("=== ISOLATION FOREST MODEL TRAINING ===")

# 1. Verify previous validation reports

with open(
    READINESS / "iforest_feature_manifest.json",
    encoding="utf-8"
) as f:
    feature_manifest = json.load(f)

with open(
    READINESS / "iforest_reference_report.json",
    encoding="utf-8"
) as f:
    reference_report = json.load(f)

with open(
    OUT / "preprocessing_summary.json",
    encoding="utf-8"
) as f:
    preprocessing_report = json.load(f)

assert feature_manifest["status"] == "passed"
assert reference_report["status"] == "passed"
assert preprocessing_report["status"] == "passed"
assert preprocessing_report["saved_imputers"] == 12

# 2. Load Train only

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

assert len(X) == 27234
assert X["run_id"].nunique() == 72
assert not X.duplicated(KEYS).any()

cohorts = {
    "main": "iforest_train_reference_keys.parquet",
    "strict": "iforest_train_strict_reference_keys.parquet"
}

expected_counts = {
    "main": 4958,
    "strict": 1296
}

report_rows = []
score_frames = []
artifacts = {}

summary = {
    "status": "pending",
    "algorithm": "IsolationForest",
    "partition": "train",
    "sklearn_version": sklearn.__version__,
    "parameters": PARAMETERS,
    "score_definition": "-model.score_samples(X)",
    "higher_score_means_more_anomalous": True,
    "decision_threshold_calibrated": False,
    "validation_accessed": False,
    "test_accessed": False,
    "models": []
}

# 3. Train models for both reference cohorts

for cohort, filename in cohorts.items():

    print(f"\n{'=' * 60}")
    print(f"COHORT: {cohort.upper()}")
    print("=" * 60)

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

    for service, info in feature_manifest["services"].items():

        features = info["selected_features"]

        service_refs = refs[
            refs["service"].eq(service)
        ].sort_values(KEYS).copy()

        assert len(service_refs) == info[
            f"{cohort}_reference_rows"
        ]

        # 4. Reuse fitted Train preprocessing

        imputer_path = PREPROCESSING / (
            f"{service}_{cohort}_imputer.joblib"
        )

        preprocessing = joblib.load(imputer_path)

        assert preprocessing["service"] == service
        assert preprocessing["cohort"] == cohort
        assert preprocessing["features"] == features
        assert preprocessing["training_rows"] == len(service_refs)

        imputer = preprocessing["imputer"]

        raw = service_refs[features].astype(float)

        matrix = imputer.transform(raw)

        assert matrix.shape == (
            len(service_refs),
            len(features)
        )

        assert np.isfinite(matrix).all()
        assert len(matrix) >= PARAMETERS["max_samples"]

        # 5. Fit Isolation Forest

        model = IsolationForest(**PARAMETERS)

        model.fit(matrix)

        assert len(model.estimators_) == 200
        assert model.max_samples_ == 216
        assert model.n_features_in_ == len(features)

        # 6. Compute continuous anomaly scores

        # Scikit-learn score_samples:
        # lower values indicate greater abnormality.
        # We reverse the sign for easier interpretation.

        scores = -model.score_samples(matrix)

        assert len(scores) == len(matrix)
        assert np.isfinite(scores).all()

        assert np.ptp(scores) > 0, (
            f"Constant anomaly scores: {service}, {cohort}"
        )

        # 7. Store a self-contained model artifact

        artifact_name = (
            f"{service}_{cohort}_iforest.joblib"
        )

        artifact = {
            "service": service,
            "cohort": cohort,
            "features": features,
            "imputer": imputer,
            "model": model,
            "parameters": PARAMETERS.copy(),
            "training_rows": len(matrix),
            "training_runs": int(
                service_refs["run_id"].nunique()
            ),
            "sklearn_version": sklearn.__version__,
            "score_definition": "-model.score_samples(X)",
            "decision_threshold": None
        }

        artifacts[artifact_name] = {
            "artifact": artifact,
            "raw": raw,
            "scores": scores
        }

        # 8. Collect training score diagnostics

        quantiles = np.quantile(
            scores,
            [0.50, 0.90, 0.95, 0.99]
        )

        row = {
            "service": service,
            "cohort": cohort,
            "training_rows": int(len(matrix)),
            "training_runs": int(
                service_refs["run_id"].nunique()
            ),
            "features": int(len(features)),
            "trees": int(len(model.estimators_)),
            "max_samples": int(model.max_samples_),
            "score_min": float(scores.min()),
            "score_mean": float(scores.mean()),
            "score_std": float(scores.std()),
            "score_p50": float(quantiles[0]),
            "score_p90": float(quantiles[1]),
            "score_p95": float(quantiles[2]),
            "score_p99": float(quantiles[3]),
            "score_max": float(scores.max()),
            "artifact": str(MODEL_DIR / artifact_name)
        }

        report_rows.append(row)
        summary["models"].append(row)

        score_frame = service_refs[KEYS].copy()

        score_frame["cohort"] = cohort
        score_frame["anomaly_score"] = scores

        score_frames.append(score_frame)

        print(
            f"{service:14s} | "
            f"rows={len(matrix):4d} | "
            f"features={len(features):2d} | "
            f"trees={len(model.estimators_)} | "
            f"mean={scores.mean():.5f} | "
            f"p95={quantiles[2]:.5f}"
        )

# 9. Global validation

assert len(artifacts) == 12
assert len(report_rows) == 12

report = pd.DataFrame(report_rows)

assert report["trees"].eq(200).all()
assert report["max_samples"].eq(216).all()

assert report.groupby("cohort").size().eq(6).all()

all_scores = pd.concat(
    score_frames,
    ignore_index=True
)

assert len(all_scores) == 6254

assert not all_scores.duplicated(
    KEYS + ["cohort"]
).any()

assert np.isfinite(
    all_scores["anomaly_score"]
).all()

# 10. Save models and verify serialized inference

for name, item in artifacts.items():

    path = MODEL_DIR / name

    joblib.dump(
        item["artifact"],
        path
    )

    loaded = joblib.load(path)

    assert loaded["features"] == (
        item["artifact"]["features"]
    )

    restored_matrix = loaded["imputer"].transform(
        item["raw"]
    )

    restored_scores = -loaded["model"].score_samples(
        restored_matrix
    )

    np.testing.assert_allclose(
        restored_scores,
        item["scores"],
        rtol=1e-10,
        atol=1e-12
    )

# 11. Export reports

report.to_csv(
    OUT / "training_report.csv",
    index=False
)

all_scores.to_parquet(
    OUT / "training_anomaly_scores.parquet",
    index=False
)

summary["status"] = "passed"
summary["models_trained"] = 12
summary["models_saved"] = 12
summary["serialization_verified"] = True
summary["total_training_score_rows"] = len(all_scores)

with open(
    OUT / "training_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

# 12. Final summary

print("\n=== FINAL MODEL TRAINING SUMMARY ===")

print(
    report[
        [
            "service",
            "cohort",
            "training_rows",
            "features",
            "trees",
            "score_mean",
            "score_p95"
        ]
    ].round(5).to_string(index=False)
)

print("\nModels trained:", len(artifacts))
print("Models saved:", len(artifacts))
print("Total training score rows:", len(all_scores))
print("Total trees:", int(report["trees"].sum()))

print("Serialization verified: True")
print("Decision threshold calibrated: False")
print("Validation accessed: False")
print("Test accessed: False")

print("\n=== OUTPUT FILES ===")
print(OUT / "training_report.csv")
print(OUT / "training_anomaly_scores.parquet")
print(OUT / "training_summary.json")
print(MODEL_DIR)

print("\nISOLATION FOREST MODEL TRAINING: PASS")
