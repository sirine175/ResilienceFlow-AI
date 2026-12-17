from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

DATA = Path("data/processed/banking")
MODELS = Path("models/tree_models")
OUT = Path("results/validation/tree_models")

OUT.mkdir(parents=True, exist_ok=True)
(MODELS / "calibrated").mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

features = pd.read_parquet(
    DATA / "features_validation.parquet"
)

labels = pd.read_parquet(
    DATA / "prediction_labels_operational_validation.parquet"
)

roles = pd.read_csv(
    "results/validation/prediction_readiness/"
    "prediction_validation_split.csv"
)

assert roles["run_id"].is_unique

cal_runs = set(
    roles.loc[roles.role == "calibration", "run_id"]
)
eval_runs = set(
    roles.loc[roles.role == "evaluation", "run_id"]
)

assert len(cal_runs) == 12
assert len(eval_runs) == 12
assert not cal_runs.intersection(eval_runs)

assert not features.duplicated(KEYS).any()
assert not labels.duplicated(KEYS).any()

onsets = pd.read_parquet(
    "results/validation/logistic_regression/"
    "evaluation_positive_onset_mapping.parquet"
)

expected = {
    60: (2427, 2410),
    180: (1801, 1778),
    300: (1244, 1233),
}

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)

def select_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)

    p1 = precision[:-1]
    r1 = recall[:-1]

    f2 = np.divide(
        5 * p1 * r1,
        4 * p1 + r1,
        out=np.zeros_like(p1),
        where=(4 * p1 + r1) > 0,
    )

    best = np.flatnonzero(
        np.isclose(f2, f2.max())
    )[-1]

    return float(thresholds[best])

reports = []
calibration_reports = []
event_reports = []
predictions = []

print("=== TREE MODEL CALIBRATION AND EVALUATION ===")

for horizon in (60, 180, 300):

    print(f"\n=== HORIZON {horizon}s ===")

    for algorithm in ("random_forest", "xgboost"):

        artifact = joblib.load(
            MODELS / "trained" /
            f"{algorithm}_{horizon}s.joblib"
        )

        target = artifact["target"]

        data = features.merge(
            labels[KEYS + [target]],
            on=KEYS,
            validate="one_to_one",
        ).merge(
            roles[["run_id", "role"]],
            on="run_id",
            validate="many_to_one",
        )

        data = data[data[target].isin([0, 1])].copy()

        cal = data[data.role == "calibration"].copy()
        evaluation = data[data.role == "evaluation"].copy()

        assert (
            len(cal), len(evaluation)
        ) == expected[horizon], (
            "Evaluation corpus differs from logistic regression",
            horizon,
            len(cal),
            len(evaluation),
        )

        preprocessor = artifact["preprocessor"]
        model = artifact["model"]
        columns = artifact["input_features"]

        Xcal = preprocessor.transform(cal[columns])
        Xeval = preprocessor.transform(evaluation[columns])

        ycal = cal[target].astype(int).to_numpy()
        yeval = evaluation[target].astype(int).to_numpy()

        raw_cal = model.predict_proba(Xcal)[:, 1]
        raw_eval = model.predict_proba(Xeval)[:, 1]

        calibrator = LogisticRegression(
            C=1000,
            solver="lbfgs",
            max_iter=2000,
        )

        calibrator.fit(logit(raw_cal), ycal)

        pcal = calibrator.predict_proba(
            logit(raw_cal)
        )[:, 1]

        threshold = select_threshold(ycal, pcal)

        peval = calibrator.predict_proba(
            logit(raw_eval)
        )[:, 1]

        pred = (peval >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            yeval, pred, labels=[0, 1]
        ).ravel()

        result = {
            "algorithm": algorithm,
            "horizon_seconds": horizon,
            "rows": len(evaluation),
            "threshold": threshold,
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision_score(
                yeval, pred, zero_division=0
            ),
            "recall": recall_score(yeval, pred),
            "f1": f1_score(yeval, pred),
            "f2": fbeta_score(yeval, pred, beta=2),
            "roc_auc": roc_auc_score(yeval, peval),
            "average_precision": average_precision_score(
                yeval, peval
            ),
            "false_positive_rate": fp / (fp + tn),
            "brier_score": brier_score_loss(yeval, peval),
        }

        reports.append(result)

        calibration_reports.append({
            "algorithm": algorithm,
            "horizon_seconds": horizon,
            "calibration_rows": len(cal),
            "threshold": threshold,
            "brier_before": brier_score_loss(ycal, raw_cal),
            "brier_after": brier_score_loss(ycal, pcal),
        })

        scored = evaluation[KEYS].copy()
        scored["algorithm"] = algorithm
        scored["horizon_seconds"] = horizon
        scored["target"] = yeval
        scored["raw_probability"] = raw_eval
        scored["probability"] = peval
        scored["prediction"] = pred

        predictions.append(scored)

        # Same event mapping as logistic regression
        mapping = onsets[
            onsets.horizon_seconds == horizon
        ].copy()

        events = mapping.merge(
            scored[KEYS + ["prediction"]],
            on=KEYS,
            how="left",
            validate="many_to_one",
        )

        assert events.prediction.notna().all()

        event_keys = [
            "run_id", "service", "future_onset_epoch"
        ]

        total_events = events.groupby(event_keys).ngroups

        anticipated = events[
            events.prediction == 1
        ].groupby(event_keys)["lead_seconds"].max()

        event_reports.append({
            "algorithm": algorithm,
            "horizon_seconds": horizon,
            "eligible_onsets": total_events,
            "anticipated_onsets": len(anticipated),
            "event_recall": (
                len(anticipated) / total_events
                if total_events else np.nan
            ),
            "mean_anticipation_seconds": anticipated.mean(),
            "median_anticipation_seconds": anticipated.median(),
        })

        artifact["probability_calibrator"] = calibrator
        artifact["calibration_input"] = "logit_probability"
        artifact["decision_threshold"] = threshold
        artifact["calibration_rows"] = len(cal)

        joblib.dump(
            artifact,
            MODELS / "calibrated" /
            f"{algorithm}_{horizon}s_calibrated.joblib",
        )

        print(
            f"{algorithm:15s} | "
            f"precision={result['precision']:.4f} | "
            f"recall={result['recall']:.4f} | "
            f"F1={result['f1']:.4f} | "
            f"F2={result['f2']:.4f} | "
            f"AP={result['average_precision']:.4f}"
        )

report = pd.DataFrame(reports)
cal_report = pd.DataFrame(calibration_reports)
event_report = pd.DataFrame(event_reports)

report.to_csv(
    OUT / "evaluation_metrics.csv", index=False
)

cal_report.to_csv(
    OUT / "calibration_report.csv", index=False
)

event_report.to_csv(
    OUT / "evaluation_event_summary.csv", index=False
)

pd.concat(predictions, ignore_index=True).to_parquet(
    OUT / "evaluation_predictions.parquet", index=False
)

print("\n=== FINAL CALIBRATION SUMMARY ===")
print(cal_report.round(5).to_string(index=False))

print("\n=== FINAL EVALUATION SUMMARY ===")
print(report.round(5).to_string(index=False))

print("\n=== EVENT ANTICIPATION ===")
print(event_report.round(4).to_string(index=False))

summary = {
    "status": "passed",
    "models_calibrated": len(report),
    "calibration_experiments": len(cal_runs),
    "evaluation_experiments": len(eval_runs),
    "same_lr_evaluation_corpus": True,
    "models_refitted": False,
    "test_accessed": False,
}

(OUT / "evaluation_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n=== SCIENTIFIC SAFEGUARDS ===")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nTREE MODEL EVALUATION: PASS")
