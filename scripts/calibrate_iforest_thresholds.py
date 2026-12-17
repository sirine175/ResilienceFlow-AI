from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/iforest")
MODEL_DIR = Path("models/iforest/trained")

KEYS = ["run_id", "epoch", "service"]

SERVICES = [
    "account",
    "auth",
    "customer",
    "notification",
    "payment",
    "transfer"
]

COHORTS = ["main", "strict"]

QUANTILE = 0.95
MIN_COMPLETENESS = 0.80
MIN_HISTORY = 0.80

print("=== ISOLATION FOREST THRESHOLD CALIBRATION ===")

# 1. Verify training status

with open(
    OUT / "training_summary.json",
    encoding="utf-8"
) as f:
    training = json.load(f)

assert training["status"] == "passed"
assert training["models_trained"] == 12
assert training["serialization_verified"] is True

# 2. Load Validation only

X = pd.read_parquet(
    BASE / "features_validation.parquet"
)

L = pd.read_parquet(
    BASE / "labels_validation.parquet"
)

assert len(X) == 9072
assert X["run_id"].nunique() == 24
assert not X.duplicated(KEYS).any()
assert not L.duplicated(KEYS).any()

data = X.merge(
    L[KEYS + ["phase", "injection_active"]],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(columns="_merge")

data["scenario"] = (
    data["run_id"].str.split("_").str[0]
)

assert set(data["service"]) == set(SERVICES)

print("Validation observations:", len(data))
print("Validation experiments:", data["run_id"].nunique())

# 3. Prepare outputs

report_rows = []
score_frames = []

manifest = {
    "status": "pending",
    "algorithm": "IsolationForest",
    "partition": "validation",
    "calibration_scenario": "S01",
    "calibration_phase": "observation",
    "calibration_quantile": QUANTILE,
    "quantile_method": "higher",
    "decision_rule": "anomaly_score > threshold",
    "minimum_feature_completeness": MIN_COMPLETENESS,
    "minimum_cpu_history": MIN_HISTORY,
    "models_refitted": False,
    "incident_labels_used_for_threshold": False,
    "test_accessed": False,
    "thresholds": {}
}

# 4. Score Validation with existing models

for cohort in COHORTS:

    print(f"\n{'=' * 60}")
    print(f"COHORT: {cohort.upper()}")
    print("=" * 60)

    manifest["thresholds"][cohort] = {}

    for service in SERVICES:

        model_path = MODEL_DIR / (
            f"{service}_{cohort}_iforest.joblib"
        )

        artifact = joblib.load(model_path)

        assert artifact["service"] == service
        assert artifact["cohort"] == cohort

        features = artifact["features"]
        imputer = artifact["imputer"]
        model = artifact["model"]

        service_data = data[
            data["service"].eq(service)
        ].sort_values(KEYS).copy()

        raw = service_data[features].astype(float)

        # 5. Data quality checks

        completeness = raw.notna().mean(axis=1)

        finite_or_missing = pd.Series(
            (~np.isinf(raw.to_numpy())).all(axis=1),
            index=raw.index
        )

        current_metrics = [
            col for col in features
            if "_60s_" not in col
        ]

        current_metrics_ok = (
            raw[current_metrics]
            .notna()
            .all(axis=1)
        )

        quality_ok = (
            service_data["availability"].eq(1)
            & service_data[
                "cpu_percent_60s_coverage"
            ].ge(MIN_HISTORY)
            & completeness.ge(MIN_COMPLETENESS)
            & finite_or_missing
            & current_metrics_ok
        ).fillna(False)

        # 6. Score eligible observations only

        service_data["anomaly_score"] = np.nan

        matrix = imputer.transform(
            raw.loc[quality_ok]
        )

        assert np.isfinite(matrix).all()

        scores = -model.score_samples(matrix)

        assert np.isfinite(scores).all()

        service_data.loc[
            quality_ok, "anomaly_score"
        ] = scores

        # 7. Select normal calibration context

        calibration_context = (
            service_data["scenario"].eq("S01")
            & service_data["phase"].eq("observation")
            & service_data["injection_active"].eq(0)
        )

        calibration_mask = (
            quality_ok & calibration_context
        )

        calibration = service_data.loc[
            calibration_mask
        ].copy()

        calibration_scores = (
            calibration["anomaly_score"]
            .to_numpy()
        )

        assert len(calibration_scores) >= 20

        assert calibration["run_id"].nunique() == 4

        assert np.isfinite(calibration_scores).all()

        # 8. Calculate the empirical P95 threshold

        threshold = float(
            np.quantile(
                calibration_scores,
                QUANTILE,
                method="higher"
            )
        )

        calibration_alerts = (
            calibration_scores > threshold
        )

        calibration_alert_rate = float(
            calibration_alerts.mean()
        )

        # 9. Apply threshold to all eligible rows

        alerts = pd.Series(
            pd.NA,
            index=service_data.index,
            dtype="Int64"
        )

        alerts.loc[quality_ok] = (
            service_data.loc[
                quality_ok, "anomaly_score"
            ].gt(threshold).astype(int)
        )

        assert alerts.loc[~quality_ok].isna().all()

        frame = service_data[
            KEYS + [
                "scenario",
                "phase",
                "injection_active",
                "anomaly_score"
            ]
        ].copy()

        frame["cohort"] = cohort
        frame["quality_ok"] = quality_ok
        frame["feature_completeness"] = completeness
        frame["calibration_row"] = calibration_mask
        frame["threshold"] = threshold
        frame["anomaly_alert"] = alerts

        score_frames.append(frame)

        model_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        info = {
            "service": service,
            "cohort": cohort,
            "threshold": threshold,
            "calibration_rows": int(len(calibration)),
            "calibration_runs": int(
                calibration["run_id"].nunique()
            ),
            "calibration_candidates": int(
                calibration_context.sum()
            ),
            "calibration_score_mean": float(
                calibration_scores.mean()
            ),
            "calibration_alerts": int(
                calibration_alerts.sum()
            ),
            "calibration_alert_rate_percent": (
                100 * calibration_alert_rate
            ),
            "validation_rows": int(len(service_data)),
            "scored_rows": int(quality_ok.sum()),
            "abstained_rows": int((~quality_ok).sum()),
            "model_path": str(model_path),
            "model_sha256": model_hash
        }

        report_rows.append(info)

        manifest["thresholds"][cohort][service] = {
            "threshold": threshold,
            "model_sha256": model_hash,
            "calibration_rows": int(len(calibration)),
            "calibration_runs": 4,
            "decision_rule": "score > threshold"
        }

        print(
            f"{service:14s} | "
            f"calibration={len(calibration):3d} | "
            f"threshold={threshold:.5f} | "
            f"normal alerts="
            f"{100 * calibration_alert_rate:.2f}% | "
            f"scored={int(quality_ok.sum())} | "
            f"abstained={int((~quality_ok).sum())}"
        )

# 10. Global validation

report = pd.DataFrame(report_rows)

all_scores = pd.concat(
    score_frames,
    ignore_index=True
)

assert len(report) == 12

assert len(all_scores) == 18144

assert not all_scores.duplicated(
    KEYS + ["cohort"]
).any()

assert report["calibration_runs"].eq(4).all()

assert (
    report["calibration_alert_rate_percent"]
    <= 5.0 + 1e-9
).all()

assert (
    all_scores["anomaly_score"].notna()
    == all_scores["quality_ok"]
).all()

assert (
    all_scores["anomaly_alert"].notna()
    == all_scores["quality_ok"]
).all()

# 11. Save calibration evidence

report.to_csv(
    OUT / "threshold_calibration_report.csv",
    index=False
)

all_scores.to_parquet(
    OUT / "validation_anomaly_scores.parquet",
    index=False
)

manifest["status"] = "passed"
manifest["calibrated_models"] = 12
manifest["validation_score_rows"] = len(all_scores)

manifest["scored_rows"] = int(
    all_scores["quality_ok"].sum()
)

manifest["abstained_rows"] = int(
    (~all_scores["quality_ok"]).sum()
)

with open(
    OUT / "calibrated_thresholds.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(manifest, f, indent=2)

# 12. Print final summary

print("\n=== FINAL CALIBRATION SUMMARY ===")

print(
    report[
        [
            "service",
            "cohort",
            "threshold",
            "calibration_rows",
            "calibration_alert_rate_percent",
            "scored_rows",
            "abstained_rows"
        ]
    ].round(5).to_string(index=False)
)

print("\nCalibrated models:", len(report))
print("Validation score rows:", len(all_scores))
print("Scored rows:", manifest["scored_rows"])
print("Abstained rows:", manifest["abstained_rows"])
print("Models refitted: False")
print("Test accessed: False")

print("\n=== OUTPUT FILES ===")
print(OUT / "threshold_calibration_report.csv")
print(OUT / "validation_anomaly_scores.parquet")
print(OUT / "calibrated_thresholds.json")

print("\nISOLATION FOREST THRESHOLD CALIBRATION: PASS")
