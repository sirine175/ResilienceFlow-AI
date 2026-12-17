from pathlib import Path
import json
import hashlib
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

BASE = Path("data/processed/banking")
READY = Path("results/validation/prediction_readiness")
OUT = Path("results/validation/logistic_regression")

PREPROCESSING = Path(
    "models/logistic_regression/preprocessing"
)

MODEL_DIR = Path(
    "models/logistic_regression/trained"
)

DOCS = Path("docs")

for folder in [OUT, MODEL_DIR, DOCS]:
    folder.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]
HORIZONS = [60, 180, 300]

VARIANTS = {
    "standard": None,
    "balanced": "balanced"
}

PARAMETERS = {
    "penalty": "l2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 3000,
    "tol": 0.0001,
    "random_state": 42
}

EXPECTED = {
    60: (14718, 511, 75),
    180: (10771, 1171, 65),
    300: (7419, 1354, 58)
}

print("=== LOGISTIC REGRESSION TRAINING ===")

# ==================================================
# 1. VERIFY PREVIOUS STEPS
# ==================================================

with open(
    READY / "supervised_feature_manifest.json",
    encoding="utf-8"
) as f:
    feature_manifest = json.load(f)

with open(
    OUT / "preprocessing_summary.json",
    encoding="utf-8"
) as f:
    preprocessing_summary = json.load(f)

assert feature_manifest["status"] == "passed"
assert preprocessing_summary["status"] == "passed"

assert preprocessing_summary["saved_preprocessors"] == 3

assert (
    preprocessing_summary["serialization_verified"]
    is True
)

assert preprocessing_summary["test_accessed"] is False

# ==================================================
# 2. LOAD TRAIN ONLY
# ==================================================

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

Y = pd.read_parquet(
    BASE /
    "prediction_labels_operational_train.parquet"
)

assert len(X) == len(Y) == 27234
assert X["run_id"].nunique() == 72

assert not X.duplicated(KEYS).any()
assert not Y.duplicated(KEYS).any()

targets = [
    f"critical_next_{h}s"
    for h in HORIZONS
]

data = X.merge(
    Y[KEYS + targets],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(
    columns="_merge"
).sort_values(KEYS).reset_index(drop=True)

report_rows = []
coefficient_rows = []
prediction_frames = []

summary = {
    "status": "pending",
    "algorithm": "LogisticRegression",
    "partition": "train",
    "protocol": "operational_prediction_v1",
    "sklearn_version": sklearn.__version__,
    "parameters": PARAMETERS,
    "variants": list(VARIANTS),
    "preprocessors_refitted": False,
    "probabilities_calibrated": False,
    "decision_threshold_calibrated": False,
    "validation_accessed": False,
    "test_accessed": False,
    "models": []
}

# ==================================================
# 3. TRAIN MODELS FOR EACH HORIZON
# ==================================================

for horizon in HORIZONS:

    print(f"\n{'='*60}")
    print(f"HORIZON: {horizon}s")
    print("="*60)

    feature_info = feature_manifest[
        "horizons"
    ][str(horizon)]

    target = feature_info["target"]

    expected_rows, expected_positive, expected_dim = (
        EXPECTED[horizon]
    )

    frame = data.loc[
        data[target].notna()
    ].copy()

    y = frame[target].astype(int).to_numpy()

    assert len(frame) == expected_rows
    assert int((y == 1).sum()) == expected_positive

    assert set(np.unique(y)) == {0, 1}

    # ==================================================
    # 4. LOAD VERIFIED TRAIN PREPROCESSOR
    # ==================================================

    path = PREPROCESSING / (
        f"lr_{horizon}s_preprocessor.joblib"
    )

    artifact_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    previous_hash = preprocessing_summary[
        "horizons"
    ][str(horizon)]["artifact_sha256"]

    assert artifact_hash == previous_hash

    prep = joblib.load(path)

    assert prep["horizon_seconds"] == horizon
    assert prep["target"] == target

    assert prep["numeric_features"] == (
        feature_info["selected_features"]
    )

    assert prep["training_rows"] == len(frame)

    current_hash = hashlib.sha256(
        frame[KEYS].to_csv(
            index=False
        ).encode("utf-8")
    ).hexdigest()

    assert current_hash == (
        prep["training_key_sha256"]
    )

    numeric_features = prep["numeric_features"]
    input_features = prep["input_features"]

    transformed_features = (
        prep["transformed_features"]
    )

    raw = frame[input_features].copy()

    raw[numeric_features] = (
        raw[numeric_features].astype(float)
    )

    matrix = np.asarray(
        prep["preprocessor"].transform(raw),
        dtype=float
    )

    assert matrix.shape == (
        expected_rows,
        expected_dim
    )

    assert np.isfinite(matrix).all()

    prevalence = float(y.mean())

    print("Training matrix:", matrix.shape)
    print("Positive prevalence:", round(prevalence, 6))

    # ==================================================
    # 5. TRAIN STANDARD AND BALANCED MODELS
    # ==================================================

    for variant, class_weight in VARIANTS.items():

        print(f"\n--- VARIANT: {variant.upper()} ---")

        model = LogisticRegression(
            **PARAMETERS,
            class_weight=class_weight
        )

        # A convergence warning must not be ignored.

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning
            )

            model.fit(matrix, y)

        assert np.array_equal(
            model.classes_,
            np.array([0, 1])
        )

        assert model.n_features_in_ == expected_dim

        assert model.coef_.shape == (
            1, expected_dim
        )

        assert np.isfinite(model.coef_).all()
        assert np.isfinite(model.intercept_).all()

        iterations = int(model.n_iter_.max())

        assert iterations < PARAMETERS["max_iter"]

        # ==================================================
        # 6. TRAINING DIAGNOSTICS
        # ==================================================

        probabilities = model.predict_proba(matrix)[:, 1]

        assert np.isfinite(probabilities).all()

        assert (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        ).ravel()

        assert tn + fp + fn + tp == len(y)

        # Threshold 0.5 is diagnostic only.
        # It is not the final decision threshold.

        row = {
            "horizon_seconds": horizon,
            "variant": variant,
            "training_rows": len(frame),
            "training_runs": int(
                frame["run_id"].nunique()
            ),
            "features": matrix.shape[1],
            "positive": int((y == 1).sum()),
            "negative": int((y == 0).sum()),
            "positive_prevalence": prevalence,
            "iterations": iterations,
            "converged": True,
            "diagnostic_threshold": 0.5,
            "accuracy": float(
                accuracy_score(y, predictions)
            ),
            "precision": float(
                precision_score(
                    y, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y, predictions, zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y, predictions, zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y, probabilities)
            ),
            "average_precision": float(
                average_precision_score(
                    y, probabilities
                )
            ),
            "random_ap_baseline": prevalence,
            "brier_score": float(
                brier_score_loss(
                    y, probabilities
                )
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }

        # ==================================================
        # 7. EXTRACT MODEL COEFFICIENTS
        # ==================================================

        coefficients = model.coef_[0]

        for feature, coefficient in zip(
            transformed_features,
            coefficients
        ):

            coefficient_rows.append({
                "horizon_seconds": horizon,
                "variant": variant,
                "feature": feature,
                "coefficient": float(coefficient),
                "absolute_coefficient": float(
                    abs(coefficient)
                )
            })

        # ==================================================
        # 8. SAVE SELF-CONTAINED MODEL
        # ==================================================

        model_path = MODEL_DIR / (
            f"lr_{horizon}s_{variant}.joblib"
        )

        artifact = {
            "algorithm": "LogisticRegression",
            "horizon_seconds": horizon,
            "variant": variant,
            "target": target,
            "numeric_features": numeric_features,
            "input_features": input_features,
            "transformed_features": transformed_features,
            "preprocessor": prep["preprocessor"],
            "model": model,
            "parameters": PARAMETERS.copy(),
            "class_weight": class_weight,
            "training_rows": len(frame),
            "training_key_sha256": current_hash,
            "preprocessor_sha256": artifact_hash,
            "decision_threshold": None,
            "probability_calibrator": None,
            "sklearn_version": sklearn.__version__
        }

        joblib.dump(artifact, model_path)

        # ==================================================
        # 9. VERIFY SERIALIZED INFERENCE
        # ==================================================

        loaded = joblib.load(model_path)

        restored_matrix = loaded[
            "preprocessor"
        ].transform(raw)

        restored_probabilities = loaded[
            "model"
        ].predict_proba(
            restored_matrix
        )[:, 1]

        np.testing.assert_allclose(
            probabilities,
            restored_probabilities,
            rtol=1e-10,
            atol=1e-12
        )

        row["artifact"] = str(model_path)

        row["artifact_sha256"] = (
            hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        )

        row["serialization_verified"] = True

        report_rows.append(row)
        summary["models"].append(row)

        # ==================================================
        # 10. STORE TRAINING PREDICTIONS
        # ==================================================

        prediction_frame = frame[KEYS].copy()

        prediction_frame["horizon_seconds"] = (
            horizon
        )

        prediction_frame["variant"] = variant
        prediction_frame["target"] = y

        prediction_frame["raw_probability"] = (
            probabilities
        )

        prediction_frame["prediction_at_05"] = (
            predictions
        )

        prediction_frames.append(
            prediction_frame
        )

        print("Converged: True")
        print("Iterations:", iterations)
        print("Accuracy:", round(row["accuracy"], 5))
        print("Precision:", round(row["precision"], 5))
        print("Recall:", round(row["recall"], 5))
        print("F1-score:", round(row["f1"], 5))
        print("ROC-AUC:", round(row["roc_auc"], 5))

        print(
            "Average Precision:",
            round(row["average_precision"], 5)
        )

        print("Model saved:", model_path.name)

# ==================================================
# 11. GLOBAL VALIDATION
# ==================================================

report = pd.DataFrame(report_rows)

coefficients = pd.DataFrame(
    coefficient_rows
)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

assert len(report) == 6

assert report.groupby(
    "horizon_seconds"
).size().eq(2).all()

assert report["converged"].all()

assert report[
    "serialization_verified"
].all()

expected_predictions = 2 * sum(
    v[0] for v in EXPECTED.values()
)

assert len(predictions) == expected_predictions

assert not predictions.duplicated(
    KEYS + [
        "horizon_seconds",
        "variant"
    ]
).any()

assert len(coefficients) == 396

# ==================================================
# 12. EXPORT SCIENTIFIC RESULTS
# ==================================================

report.to_csv(
    OUT / "training_report.csv",
    index=False
)

coefficients.to_csv(
    OUT / "model_coefficients.csv",
    index=False
)

predictions.to_parquet(
    OUT / "training_predictions.parquet",
    index=False
)

summary["status"] = "passed"
summary["models_trained"] = 6
summary["models_saved"] = 6
summary["serialization_verified"] = True

summary["training_prediction_rows"] = (
    len(predictions)
)

with open(
    OUT / "training_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

# ==================================================
# 13. REPORT-READY DOCUMENTATION
# ==================================================

lines = [
    "# K09 - Logistic Regression training",
    "",
    "## Experimental methodology",
    "",
    "- Three prediction horizons: 60, 180, 300 seconds.",
    "- Standard and balanced variants.",
    "- L2 regularization with C=1.",
    "- LBFGS optimization.",
    "- Train-only preprocessing reused without refitting.",
    "- Six models successfully trained and serialized.",
    "",
    "## Training diagnostics",
    "",
    "| Horizon | Variant | Iterations | Precision | Recall | F1 | ROC-AUC | AP |",
    "|---|---|---:|---:|---:|---:|---:|---:|"
]

for r in report.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.variant} | "
        f"{r.iterations} | "
        f"{r.precision:.4f} | "
        f"{r.recall:.4f} | "
        f"{r.f1:.4f} | "
        f"{r.roc_auc:.4f} | "
        f"{r.average_precision:.4f} |"
    )

lines.extend([
    "",
    "## Scientific limitations",
    "",
    "- Metrics are computed on training observations.",
    "- They do not establish generalization performance.",
    "- The 0.5 threshold is for diagnostics only.",
    "- Weighted probability outputs are not calibrated risks.",
    "- Correlated features complicate coefficient interpretation.",
    "- No model has been selected using Validation.",
    "- Test remains locked.",
    ""
])

report_path = DOCS / "k09_logistic_regression_training.md"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n=== FINAL LR TRAINING SUMMARY ===")

print(
    report[
        [
            "horizon_seconds",
            "variant",
            "training_rows",
            "features",
            "iterations",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision"
        ]
    ].round(5).to_string(index=False)
)

print("\nModels trained:", len(report))
print("Models saved:", len(report))
print("Training prediction rows:", len(predictions))
print("Coefficients exported:", len(coefficients))

print("All models converged: True")
print("Serialization verified: True")
print("Preprocessors refitted: False")
print("Probability calibration: False")
print("Validation accessed: False")
print("Test accessed: False")

print("Scientific report:", report_path)

print("\nLOGISTIC REGRESSION TRAINING: PASS")
