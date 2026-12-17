from pathlib import Path
import json
import hashlib
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

BASE = Path("data/processed/banking")
PREP = Path("models/logistic_regression/preprocessing")
MODELS = Path("models/tree_models/trained")
OUT = Path("results/validation/tree_models")

MODELS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]
HORIZONS = [60, 180, 300]

print("=== RANDOM FOREST AND XGBOOST TRAINING ===")

X = pd.read_parquet(BASE / "features_train.parquet")

Y = pd.read_parquet(
    BASE / "prediction_labels_operational_train.parquet"
)

targets = [f"critical_next_{h}s" for h in HORIZONS]

assert len(X) == len(Y) == 27234
assert X["run_id"].nunique() == 72
assert not X.duplicated(KEYS).any()
assert not Y.duplicated(KEYS).any()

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

rows = []
importances = []

for horizon in HORIZONS:

    print(f"\n=== HORIZON {horizon}s ===")

    target = f"critical_next_{horizon}s"

    frame = data[data[target].notna()].copy()

    y = frame[target].astype(int).to_numpy()

    assert set(np.unique(y)) == {0, 1}

    prep_path = PREP / f"lr_{horizon}s_preprocessor.joblib"

    prep = joblib.load(prep_path)

    key_hash = hashlib.sha256(
        frame[KEYS].to_csv(index=False).encode("utf-8")
    ).hexdigest()

    assert key_hash == prep["training_key_sha256"]
    assert prep["training_rows"] == len(frame)

    raw = frame[prep["input_features"]].copy()

    numeric = prep["numeric_features"]

    raw[numeric] = raw[numeric].astype(float)

    matrix = np.asarray(
        prep["preprocessor"].transform(raw),
        dtype=float
    )

    assert np.isfinite(matrix).all()

    print("Training matrix:", matrix.shape)
    print("Positive observations:", int(y.sum()))

    algorithms = {

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=4
        ),

        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=4
        )
    }

    for name, model in algorithms.items():

        print(f"\n--- {name.upper()} ---")

        start = time.perf_counter()

        model.fit(matrix, y)

        elapsed = time.perf_counter() - start

        assert np.array_equal(model.classes_, [0, 1])

        probabilities = model.predict_proba(matrix)[:, 1]

        assert np.isfinite(probabilities).all()

        predictions = (probabilities >= 0.5).astype(int)

        path = MODELS / f"{name}_{horizon}s.joblib"

        artifact = {
            "algorithm": name,
            "horizon_seconds": horizon,
            "target": target,
            "numeric_features": numeric,
            "input_features": prep["input_features"],
            "transformed_features": prep["transformed_features"],
            "preprocessor": prep["preprocessor"],
            "model": model,
            "training_rows": len(frame),
            "training_key_sha256": key_hash,
            "decision_threshold": None,
            "probability_calibrator": None
        }

        joblib.dump(artifact, path)

        # Verify saved model

        loaded = joblib.load(path)

        restored = loaded["preprocessor"].transform(raw)

        restored_p = loaded["model"].predict_proba(
            restored
        )[:, 1]

        np.testing.assert_allclose(
            probabilities,
            restored_p,
            rtol=1e-7,
            atol=1e-9
        )

        result = {
            "algorithm": name,
            "horizon_seconds": horizon,
            "training_rows": len(frame),
            "features": matrix.shape[1],
            "precision": float(
                precision_score(y, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(y, predictions, zero_division=0)
            ),
            "f1": float(
                f1_score(y, predictions, zero_division=0)
            ),
            "roc_auc": float(
                roc_auc_score(y, probabilities)
            ),
            "average_precision": float(
                average_precision_score(y, probabilities)
            ),
            "training_seconds": round(elapsed, 3),
            "artifact": str(path),
            "artifact_sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        }

        rows.append(result)

        for feature, importance in zip(
            prep["transformed_features"],
            model.feature_importances_
        ):

            importances.append({
                "algorithm": name,
                "horizon_seconds": horizon,
                "feature": feature,
                "importance": float(importance)
            })

        for key in [
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
            "training_seconds"
        ]:
            print(f"{key}: {result[key]:.5f}")

        print("Saved:", path.name)

report = pd.DataFrame(rows)

assert len(report) == 6

report.to_csv(
    OUT / "training_report.csv",
    index=False
)

pd.DataFrame(importances).to_csv(
    OUT / "feature_importances.csv",
    index=False
)

summary = {
    "status": "passed",
    "models_trained": len(report),
    "partition": "train",
    "preprocessors_refitted": False,
    "validation_accessed": False,
    "test_accessed": False,
    "serialization_verified": True,
    "models": rows
}

with open(
    OUT / "training_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

print("\n=== FINAL TRAINING SUMMARY ===")

print(
    report.drop(
        columns=["artifact", "artifact_sha256"]
    ).round(5).to_string(index=False)
)

print("\nModels trained:", len(report))
print("Serialization verified: True")
print("Validation accessed: False")
print("Test accessed: False")

print("\nRF AND XGBOOST TRAINING: PASS")
