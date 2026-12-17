from pathlib import Path
import json
import hashlib
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    fbeta_score,
    f1_score,
    brier_score_loss,
    log_loss
)

BASE = Path("data/processed/banking")
READY = Path("results/validation/prediction_readiness")
OUT = Path("results/validation/logistic_regression")

TRAINED = Path("models/logistic_regression/trained")
CALIBRATED = Path("models/logistic_regression/calibrated")

for folder in [OUT, READY, CALIBRATED]:
    folder.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]
HORIZONS = [60, 180, 300]
VARIANTS = ["standard", "balanced"]
SEED = 42

print("=== LOGISTIC REGRESSION CALIBRATION ===")

# ==================================================
# 1. VERIFY TRAINED MODELS
# ==================================================

with open(
    OUT / "training_summary.json",
    encoding="utf-8"
) as f:
    training = json.load(f)

assert training["status"] == "passed"
assert training["models_trained"] == 6
assert training["serialization_verified"] is True
assert training["test_accessed"] is False

# ==================================================
# 2. LOAD VALIDATION ONLY
# ==================================================

X = pd.read_parquet(
    BASE / "features_validation.parquet"
)

Y = pd.read_parquet(
    BASE /
    "prediction_labels_operational_validation.parquet"
)

assert len(X) == len(Y) == 9072
assert X["run_id"].nunique() == 24

assert not X.duplicated(KEYS).any()
assert not Y.duplicated(KEYS).any()

targets = [
    f"critical_next_{h}s"
    for h in HORIZONS
]

data = X.merge(
    Y[KEYS + [
        "scenario",
        "phase",
        "current_state_eligible"
    ] + targets],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(
    columns="_merge"
).sort_values(KEYS).reset_index(drop=True)

assert data["current_state_eligible"].notna().all()

# ==================================================
# 3. GROUPED VALIDATION SPLIT
# ==================================================

runs = data[
    ["run_id", "scenario"]
].drop_duplicates().sort_values(
    ["scenario", "run_id"]
)

assert len(runs) == 24
assert runs.groupby("scenario").size().eq(4).all()

assert set(runs["scenario"]) == {
    "S01", "S02", "S03",
    "S04", "S05", "S06"
}

rng = np.random.default_rng(SEED)

split_rows = []

for scenario, frame in runs.groupby("scenario"):

    ids = frame["run_id"].to_numpy()

    shuffled = rng.permutation(ids)

    for i, run_id in enumerate(shuffled):

        split_rows.append({
            "run_id": run_id,
            "scenario": scenario,
            "role": (
                "calibration"
                if i < 2 else "evaluation"
            )
        })

split = pd.DataFrame(split_rows).sort_values(
    "run_id"
).reset_index(drop=True)

assert split["role"].value_counts().eq(12).all()

assert split.groupby(
    ["scenario", "role"]
).size().eq(2).all()

split_path = READY / "prediction_validation_split.csv"

# Reuse the same assignment in future algorithms.

if split_path.exists():

    existing = pd.read_csv(
        split_path
    ).sort_values(
        "run_id"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        existing,
        split
    )

else:

    split.to_csv(
        split_path,
        index=False
    )

split_hash = hashlib.sha256(
    split_path.read_bytes()
).hexdigest()

data = data.merge(
    split[["run_id", "role"]],
    on="run_id",
    how="left",
    validate="many_to_one"
)

assert data["role"].notna().all()

print("\n=== VALIDATION RUN SPLIT ===")

print(
    pd.crosstab(
        split["scenario"],
        split["role"]
    ).to_string()
)

# ==================================================
# 4. PREPARE OUTPUTS
# ==================================================

report_rows = []
prediction_frames = []
threshold_frames = []

summary = {
    "status": "pending",
    "algorithm": "LogisticRegression",
    "calibration_method": "sigmoid_on_decision_function",
    "calibration_regularization_C": 1000.0,
    "threshold_objective": "maximize_F2",
    "decision_rule": "calibrated_probability >= threshold",
    "split_seed": SEED,
    "split_file": str(split_path),
    "split_sha256": split_hash,
    "calibration_runs": 12,
    "evaluation_runs": 12,
    "models_refitted": False,
    "preprocessors_refitted": False,
    "evaluation_used_for_calibration": False,
    "evaluation_metrics_computed": False,
    "test_accessed": False,
    "models": []
}

# ==================================================
# 5. CALIBRATE EACH MODEL
# ==================================================

for horizon in HORIZONS:

    target = f"critical_next_{horizon}s"

    known = data[target].notna()

    assert data.loc[
        known,
        "current_state_eligible"
    ].all()

    # Score currently eligible observations,
    # even when the future target is unknown.

    frame = data.loc[
        data["current_state_eligible"]
    ].copy().reset_index(drop=True)

    calibration_mask = (
        frame["role"].eq("calibration")
        & frame[target].notna()
    ).to_numpy()

    y_cal = frame.loc[
        calibration_mask,
        target
    ].astype(int).to_numpy()

    assert set(np.unique(y_cal)) == {0, 1}

    print(f"\n{'='*60}")
    print(f"HORIZON: {horizon}s")
    print("="*60)

    print("Calibration rows:", len(y_cal))
    print("Positive rows:", int(y_cal.sum()))
    print("Negative rows:", int((y_cal == 0).sum()))

    for variant in VARIANTS:

        print(f"\n--- VARIANT: {variant.upper()} ---")

        model_path = TRAINED / (
            f"lr_{horizon}s_{variant}.joblib"
        )

        source_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        training_info = next(
            row for row in training["models"]
            if row["horizon_seconds"] == horizon
            and row["variant"] == variant
        )

        assert source_hash == (
            training_info["artifact_sha256"]
        )

        artifact = joblib.load(model_path)

        assert artifact["horizon_seconds"] == horizon
        assert artifact["variant"] == variant

        raw = frame[
            artifact["input_features"]
        ].copy()

        features = artifact["numeric_features"]

        raw[features] = raw[features].astype(float)

        assert not np.isinf(
            raw[features].to_numpy()
        ).any()

        matrix = np.asarray(
            artifact["preprocessor"].transform(raw),
            dtype=float
        )

        assert np.isfinite(matrix).all()

        model = artifact["model"]

        assert np.array_equal(
            model.classes_, [0, 1]
        )

        logits = model.decision_function(
            matrix
        ).reshape(-1, 1)

        raw_probabilities = model.predict_proba(
            matrix
        )[:, 1]

        assert np.isfinite(logits).all()
        assert np.isfinite(raw_probabilities).all()

        # ==================================================
        # 6. SIGMOID PROBABILITY CALIBRATION
        # ==================================================

        calibrator = LogisticRegression(
            C=1000.0,
            solver="lbfgs",
            max_iter=2000
        )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning
            )

            calibrator.fit(
                logits[calibration_mask],
                y_cal
            )

        assert np.array_equal(
            calibrator.classes_, [0, 1]
        )

        # Preserve the ordering of anomaly risks.

        assert calibrator.coef_[0, 0] > 0, (
            "Calibration slope must be positive"
        )

        calibrated_probabilities = (
            calibrator.predict_proba(logits)[:, 1]
        )

        assert np.isfinite(
            calibrated_probabilities
        ).all()

        p_cal = calibrated_probabilities[
            calibration_mask
        ]

        raw_cal = raw_probabilities[
            calibration_mask
        ]

        # ==================================================
        # 7. FIND F2-OPTIMAL THRESHOLD
        # ==================================================

        precision, recall, thresholds = (
            precision_recall_curve(
                y_cal,
                p_cal
            )
        )

        precision = precision[:-1]
        recall = recall[:-1]

        denominator = 4*precision + recall

        f2 = np.divide(
            5*precision*recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0
        )

        maximum_f2 = float(f2.max())

        candidates = np.flatnonzero(
            np.isclose(
                f2, maximum_f2,
                rtol=0, atol=1e-12
            )
        )

        # Tie-break: prefer the highest threshold.

        best = candidates[-1]

        threshold = float(thresholds[best])

        assert 0 <= threshold <= 1

        cal_predictions = (
            p_cal >= threshold
        ).astype(int)

        final_f2 = float(
            fbeta_score(
                y_cal,
                cal_predictions,
                beta=2,
                zero_division=0
            )
        )

        assert np.isclose(
            final_f2, maximum_f2
        )

        threshold_frames.append(
            pd.DataFrame({
                "horizon_seconds": horizon,
                "variant": variant,
                "threshold": thresholds,
                "precision": precision,
                "recall": recall,
                "f2": f2,
                "selected": (
                    np.arange(len(thresholds)) == best
                )
            })
        )

        # ==================================================
        # 8. CALIBRATION DIAGNOSTICS
        # ==================================================

        row = {
            "horizon_seconds": horizon,
            "variant": variant,
            "calibration_rows": len(y_cal),
            "calibration_positive": int(y_cal.sum()),
            "calibration_negative": int(
                (y_cal == 0).sum()
            ),
            "calibration_slope": float(
                calibrator.coef_[0, 0]
            ),
            "calibration_intercept": float(
                calibrator.intercept_[0]
            ),
            "brier_before": float(
                brier_score_loss(y_cal, raw_cal)
            ),
            "brier_after": float(
                brier_score_loss(y_cal, p_cal)
            ),
            "log_loss_before": float(
                log_loss(y_cal, raw_cal, labels=[0, 1])
            ),
            "log_loss_after": float(
                log_loss(y_cal, p_cal, labels=[0, 1])
            ),
            "threshold": threshold,
            "precision": float(
                precision_score(
                    y_cal, cal_predictions,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_cal, cal_predictions,
                    zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_cal, cal_predictions,
                    zero_division=0
                )
            ),
            "f2": final_f2
        }

        # ==================================================
        # 9. SAVE CALIBRATED MODEL
        # ==================================================

        calibrated_artifact = {
            **artifact,
            "probability_calibrator": calibrator,
            "decision_threshold": threshold,
            "decision_rule": (
                "calibrated_probability >= threshold"
            ),
            "source_model_sha256": source_hash,
            "validation_split_sha256": split_hash,
            "calibration_method": (
                "sigmoid_on_decision_function"
            )
        }

        path = CALIBRATED / (
            f"lr_{horizon}s_{variant}_calibrated.joblib"
        )

        joblib.dump(
            calibrated_artifact,
            path
        )

        loaded = joblib.load(path)

        restored = loaded[
            "probability_calibrator"
        ].predict_proba(logits)[:, 1]

        np.testing.assert_allclose(
            restored,
            calibrated_probabilities,
            rtol=1e-10,
            atol=1e-12
        )

        assert loaded["decision_threshold"] == threshold

        row["artifact"] = str(path)

        row["artifact_sha256"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        report_rows.append(row)
        summary["models"].append(row)

        # ==================================================
        # 10. STORE VALIDATION PREDICTIONS
        # ==================================================

        predictions = frame[
            KEYS + ["scenario", "phase", "role"]
        ].copy()

        predictions["horizon_seconds"] = horizon
        predictions["variant"] = variant
        predictions["target"] = frame[target]

        predictions["raw_probability"] = (
            raw_probabilities
        )

        predictions["calibrated_probability"] = (
            calibrated_probabilities
        )

        predictions["decision_threshold"] = threshold

        predictions["prediction"] = (
            calibrated_probabilities >= threshold
        ).astype(int)

        predictions["feature_completeness"] = (
            raw[features].notna().mean(axis=1)
        )

        prediction_frames.append(predictions)

        print("Calibration slope:",
              round(row["calibration_slope"], 6))

        print("Brier before:",
              round(row["brier_before"], 6))

        print("Brier after:",
              round(row["brier_after"], 6))

        print("Selected threshold:",
              round(threshold, 6))

        print("Calibration precision:",
              round(row["precision"], 5))

        print("Calibration recall:",
              round(row["recall"], 5))

        print("Calibration F2:",
              round(row["f2"], 5))

        print("Saved:", path.name)

# ==================================================
# 11. GLOBAL VALIDATION
# ==================================================

report = pd.DataFrame(report_rows)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

threshold_search = pd.concat(
    threshold_frames,
    ignore_index=True
)

assert len(report) == 6

assert not predictions.duplicated(
    KEYS + ["horizon_seconds", "variant"]
).any()

assert threshold_search.groupby(
    ["horizon_seconds", "variant"]
)["selected"].sum().eq(1).all()

cal_runs = set(
    split.loc[
        split["role"].eq("calibration"),
        "run_id"
    ]
)

eval_runs = set(
    split.loc[
        split["role"].eq("evaluation"),
        "run_id"
    ]
)

assert not cal_runs.intersection(eval_runs)
assert len(cal_runs) == len(eval_runs) == 12

assert len(predictions) == (
    int(data["current_state_eligible"].sum()) * 6
)

# ==================================================
# 12. EXPORT SCIENTIFIC EVIDENCE
# ==================================================

report.to_csv(
    OUT / "calibration_report.csv",
    index=False
)

predictions.to_parquet(
    OUT / "validation_predictions.parquet",
    index=False
)

threshold_search.to_csv(
    OUT / "threshold_search.csv",
    index=False
)

summary["status"] = "passed"
summary["models_calibrated"] = 6
summary["calibration_evaluation_disjoint"] = True
summary["serialization_verified"] = True

summary["prediction_rows"] = len(predictions)

summary["known_target_prediction_rows"] = int(
    predictions["target"].notna().sum()
)

with open(
    OUT / "calibration_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

# ==================================================
# 13. REPORT DOCUMENTATION
# ==================================================

lines = [
    "# K09 - Logistic Regression calibration",
    "",
    "## Protocol",
    "",
    "- Validation split by complete experimental runs.",
    "- 12 calibration runs and 12 evaluation runs.",
    "- Two runs per scenario in each role.",
    "- Sigmoid calibration fitted on raw model logits.",
    "- Threshold selection by maximum F2.",
    "- Ties resolved using the highest threshold.",
    "- Original trained models preserved.",
    "- Unknown future targets excluded from calibration.",
    "- Test remains locked.",
    "",
    "## Calibration-fit diagnostics",
    "",
    "| Horizon | Variant | Threshold | Brier before | Brier after | Precision | Recall | F2 |",
    "|---|---|---:|---:|---:|---:|---:|---:|"
]

for r in report.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.variant} | "
        f"{r.threshold:.5f} | "
        f"{r.brier_before:.5f} | "
        f"{r.brier_after:.5f} | "
        f"{r.precision:.4f} | "
        f"{r.recall:.4f} | "
        f"{r.f2:.4f} |"
    )

lines.extend([
    "",
    "## Scientific limitations",
    "",
    "- Reported calibration metrics are in-sample",
    "  diagnostics on the calibration subset.",
    "- The same calibration subset selects thresholds.",
    "- F2 is a recall-oriented experimental objective,",
    "  not a validated business cost function.",
    "- Independent calibration quality must be assessed",
    "  on the reserved evaluation runs.",
    "- Five-minute targets exclude short scenarios.",
    "- No final model selection performed.",
    ""
])

doc = Path("docs/k09_probability_calibration.md")

doc.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n=== FINAL CALIBRATION SUMMARY ===")

print(
    report[
        [
            "horizon_seconds",
            "variant",
            "calibration_rows",
            "threshold",
            "brier_before",
            "brier_after",
            "precision",
            "recall",
            "f1",
            "f2"
        ]
    ].round(5).to_string(index=False)
)

print("\nModels calibrated:", len(report))
print("Calibration experiments:", len(cal_runs))
print("Evaluation experiments:", len(eval_runs))
print("Prediction rows:", len(predictions))

print(
    "Known-target prediction rows:",
    summary["known_target_prediction_rows"]
)

print("Calibration/evaluation disjoint: True")
print("Models refitted: False")
print("Evaluation metrics computed: False")
print("Test accessed: False")
print("Report:", doc)

print("\nLOGISTIC REGRESSION CALIBRATION: PASS")
