from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)

BASE = Path("data/processed/banking")
READY = Path("results/validation/prediction_readiness")
OUT = Path("results/validation/logistic_regression")

KEYS = ["run_id", "epoch", "service"]

HORIZONS = [60, 180, 300]
VARIANTS = ["standard", "balanced"]

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

EXPECTED = {
    60: (2410, 99, 2311),
    180: (1778, 220, 1558),
    300: (1233, 240, 993)
}

print("=== LOGISTIC REGRESSION SCIENTIFIC EVALUATION ===")

# ==================================================
# 1. VERIFY PREVIOUS SCIENTIFIC RESULTS
# ==================================================

with open(
    OUT / "training_summary.json",
    encoding="utf-8"
) as f:
    training = json.load(f)

with open(
    OUT / "calibration_summary.json",
    encoding="utf-8"
) as f:
    calibration = json.load(f)

assert training["status"] == "passed"
assert calibration["status"] == "passed"

assert calibration["models_calibrated"] == 6
assert calibration["calibration_evaluation_disjoint"]
assert calibration["test_accessed"] is False

split_path = READY / "prediction_validation_split.csv"

split_hash = hashlib.sha256(
    split_path.read_bytes()
).hexdigest()

assert split_hash == calibration["split_sha256"]

split = pd.read_csv(split_path)

assert len(split) == 24
assert split["run_id"].is_unique

cal_runs = set(
    split.loc[
        split["role"].eq("calibration"), "run_id"
    ]
)

eval_runs = set(
    split.loc[
        split["role"].eq("evaluation"), "run_id"
    ]
)

assert len(cal_runs) == len(eval_runs) == 12
assert not cal_runs.intersection(eval_runs)

# ==================================================
# 2. LOAD EXISTING VALIDATION EVIDENCE
# ==================================================

predictions = pd.read_parquet(
    OUT / "validation_predictions.parquet"
)

labels = pd.read_parquet(
    BASE /
    "prediction_labels_operational_validation.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_validation.parquet"
)

assert len(predictions) == 35904
assert len(labels) == 9072

assert not labels.duplicated(KEYS).any()
assert not states.duplicated(KEYS).any()

assert not predictions.duplicated(
    KEYS + ["horizon_seconds", "variant"]
).any()

assert predictions["target"].notna().sum() == 21786

labels = labels[
    labels["run_id"].isin(eval_runs)
].copy()

states = states[
    states["run_id"].isin(eval_runs)
].copy()

predictions = predictions[
    predictions["run_id"].isin(eval_runs)
].copy()

assert predictions["role"].eq("evaluation").all()

assert labels["run_id"].nunique() == 12

pd.testing.assert_frame_equal(
    labels[KEYS].sort_values(KEYS).reset_index(drop=True),
    states[KEYS].sort_values(KEYS).reset_index(drop=True)
)

print("\nEvaluation experiments:", len(eval_runs))
print("Evaluation observations:", len(labels))

metric_rows = []
coverage_rows = []
reliability_rows = []
event_rows = []
evaluation_frames = []
onset_frames = []

# ==================================================
# 3. CLASSIFICATION METRICS
# ==================================================

def divide(a, b):
    return float(a / b) if b else np.nan


def evaluate(y, probabilities, decisions):

    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    decisions = np.asarray(decisions, dtype=int)

    assert np.isfinite(probabilities).all()
    assert np.isin(decisions, [0, 1]).all()

    tn, fp, fn, tp = confusion_matrix(
        y,
        decisions,
        labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(y)) == 2

    return {
        "rows": len(y),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": divide(tp + tn, len(y)),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "specificity": divide(tn, tn + fp),
        "f1": divide(2*tp, 2*tp + fp + fn),
        "f2": divide(5*tp, 5*tp + fp + 4*fn),
        "false_positive_rate": divide(fp, fp + tn),
        "alert_rate": divide(tp + fp, len(y)),
        "roc_auc": (
            float(roc_auc_score(y, probabilities))
            if both_classes else np.nan
        ),
        "average_precision": (
            float(average_precision_score(y, probabilities))
            if both_classes else np.nan
        ),
        "prevalence": float(y.mean()),
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),
        "log_loss": float(
            log_loss(y, probabilities, labels=[0, 1])
        )
    }


def collect_metrics(
    frame,
    horizon,
    variant,
    decision_mode,
    probability_col,
    prediction_col
):

    groups = [("global", "all", frame)]

    for dimension in [
        "scenario", "service", "phase", "run_id"
    ]:

        for group, subset in frame.groupby(dimension):

            groups.append(
                (dimension, group, subset)
            )

    for scope, group, subset in groups:

        result = evaluate(
            subset["target"],
            subset[probability_col],
            subset[prediction_col]
        )

        metric_rows.append({
            "horizon_seconds": horizon,
            "variant": variant,
            "decision_mode": decision_mode,
            "scope": scope,
            "group": group,
            **result
        })


# ==================================================
# 4. MAP POSITIVE TARGETS TO CONFIRMED ONSETS
# ==================================================

def build_onset_mapping(horizon):

    target = f"critical_next_{horizon}s"

    positives = labels.loc[
        labels[target].eq(1),
        KEYS + ["scenario"]
    ]

    rows = []

    for (run_id, service), group in states.groupby(
        ["run_id", "service"]
    ):

        group = group.sort_values("epoch")

        epochs = group["epoch"].to_numpy()

        assert np.all(
            np.diff(epochs) == 10
        )

        values = group[CRITERIA].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        confirmed = (
            (values[:-2] == 1)
            & (values[1:-1] == 1)
            & (values[2:] == 1)
        ).any(axis=1)

        onsets = epochs[:-2][confirmed]

        eligible = positives[
            positives["run_id"].eq(run_id)
            & positives["service"].eq(service)
        ]

        for r in eligible.itertuples():

            position = np.searchsorted(
                onsets, r.epoch, side="right"
            )

            assert position < len(onsets)

            onset = int(onsets[position])
            lead = onset - int(r.epoch)

            assert 0 < lead <= horizon

            rows.append({
                "run_id": run_id,
                "epoch": r.epoch,
                "service": service,
                "horizon_seconds": horizon,
                "scenario": r.scenario,
                "future_onset_epoch": onset,
                "lead_seconds": lead
            })

    mapping = pd.DataFrame(rows)

    assert len(mapping) == len(positives)
    assert not mapping.duplicated(KEYS).any()

    return mapping


# ==================================================
# 5. EVALUATE EACH HORIZON
# ==================================================

for horizon in HORIZONS:

    print(f"\n{'='*60}")
    print(f"HORIZON: {horizon}s")
    print("="*60)

    target = f"critical_next_{horizon}s"

    full = labels[
        KEYS + [
            "scenario",
            "phase",
            "current_state_eligible",
            target
        ]
    ].rename(
        columns={target: "target"}
    ).copy()

    known = full["target"].notna()

    expected_rows, expected_pos, expected_neg = (
        EXPECTED[horizon]
    )

    assert int(known.sum()) == expected_rows
    assert full["target"].eq(1).sum() == expected_pos
    assert full["target"].eq(0).sum() == expected_neg

    assert full.loc[
        known, "current_state_eligible"
    ].all()

    onset_mapping = build_onset_mapping(horizon)

    onset_frames.append(onset_mapping)

    # --------------------------------------------------
    # 5.1. Majority baseline
    # --------------------------------------------------

    train_info = next(
        row for row in training["models"]
        if row["horizon_seconds"] == horizon
        and row["variant"] == "standard"
    )

    train_prevalence = float(
        train_info["positive_prevalence"]
    )

    baseline = full.loc[known].copy()

    baseline["baseline_probability"] = train_prevalence
    baseline["baseline_prediction"] = 0

    collect_metrics(
        baseline,
        horizon,
        "majority",
        "always_negative",
        "baseline_probability",
        "baseline_prediction"
    )

    # --------------------------------------------------
    # 5.2. Standard and Balanced models
    # --------------------------------------------------

    for variant in VARIANTS:

        info = next(
            row for row in calibration["models"]
            if row["horizon_seconds"] == horizon
            and row["variant"] == variant
        )

        threshold = float(info["threshold"])

        model_path = Path(info["artifact"])

        assert hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest() == info["artifact_sha256"]

        source = predictions[
            predictions["horizon_seconds"].eq(horizon)
            & predictions["variant"].eq(variant)
        ][
            KEYS + [
                "target",
                "raw_probability",
                "calibrated_probability",
                "decision_threshold",
                "prediction",
                "feature_completeness"
            ]
        ].rename(
            columns={"target": "saved_target"}
        )

        frame = full.merge(
            source,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True
        )

        scored = frame["_merge"].eq("both")

        assert np.array_equal(
            scored.to_numpy(),
            frame["current_state_eligible"].to_numpy()
        )

        np.testing.assert_allclose(
            frame.loc[scored, "target"].to_numpy(
                dtype=float
            ),
            frame.loc[scored, "saved_target"].to_numpy(
                dtype=float
            ),
            equal_nan=True
        )

        assert frame.loc[
            scored, "calibrated_probability"
        ].between(0, 1).all()

        assert frame.loc[
            scored, "raw_probability"
        ].between(0, 1).all()

        np.testing.assert_allclose(
            frame.loc[scored, "decision_threshold"],
            threshold
        )

        assert np.array_equal(
            frame.loc[scored, "prediction"].astype(int),
            frame.loc[
                scored, "calibrated_probability"
            ].ge(threshold).astype(int)
        )

        frame["raw_prediction_05"] = np.where(
            scored,
            frame["raw_probability"].ge(0.5).astype(int),
            np.nan
        )

        frame["horizon_seconds"] = horizon
        frame["variant"] = variant
        frame["scored"] = scored

        frame = frame.drop(
            columns=["_merge", "saved_target"]
        )

        evaluated = frame[
            frame["target"].notna()
            & frame["scored"]
        ].copy()

        assert len(evaluated) == expected_rows

        # Compare uncalibrated 0.5 and optimized decisions.

        collect_metrics(
            evaluated,
            horizon,
            variant,
            "raw_05",
            "raw_probability",
            "raw_prediction_05"
        )

        collect_metrics(
            evaluated,
            horizon,
            variant,
            "calibrated",
            "calibrated_probability",
            "prediction"
        )

        # --------------------------------------------------
        # 6. OPERATIONAL COVERAGE
        # --------------------------------------------------

        coverage_rows.append({
            "horizon_seconds": horizon,
            "variant": variant,
            "total_observations": len(frame),
            "scored_observations": int(scored.sum()),
            "abstained_observations": int((~scored).sum()),
            "known_targets": expected_rows,
            "scored_unknown_targets": int(
                (
                    scored & frame["target"].isna()
                ).sum()
            ),
            "inference_coverage": float(scored.mean()),
            "label_coverage": expected_rows / len(frame)
        })

        # --------------------------------------------------
        # 7. RELIABILITY CURVE DATA
        # --------------------------------------------------

        for column in [
            "raw_probability",
            "calibrated_probability"
        ]:

            bins = np.minimum(
                (
                    evaluated[column].to_numpy() * 10
                ).astype(int),
                9
            )

            reliability = evaluated.assign(
                probability_bin=bins
            )

            for index, subset in reliability.groupby(
                "probability_bin"
            ):

                reliability_rows.append({
                    "horizon_seconds": horizon,
                    "variant": variant,
                    "probability_type": column,
                    "bin": int(index),
                    "observations": len(subset),
                    "mean_probability": float(
                        subset[column].mean()
                    ),
                    "observed_frequency": float(
                        subset["target"].mean()
                    )
                })

        # --------------------------------------------------
        # 8. EVENT-LEVEL ANTICIPATION
        # --------------------------------------------------

        positive_predictions = evaluated[
            evaluated["target"].eq(1)
        ].merge(
            onset_mapping[
                KEYS + [
                    "future_onset_epoch",
                    "lead_seconds"
                ]
            ],
            on=KEYS,
            validate="one_to_one"
        )

        assert len(positive_predictions) == expected_pos

        for keys, event in positive_predictions.groupby(
            [
                "run_id", "scenario", "service",
                "future_onset_epoch"
            ]
        ):

            run_id, scenario, service, onset = keys

            alerts = event[
                event["prediction"].eq(1)
            ]

            detected = not alerts.empty

            first_alert_epoch = (
                int(alerts["epoch"].min())
                if detected else None
            )

            lead = (
                int(onset - first_alert_epoch)
                if detected else None
            )

            assert lead is None or 0 < lead <= horizon

            event_rows.append({
                "horizon_seconds": horizon,
                "variant": variant,
                "run_id": run_id,
                "scenario": scenario,
                "service": service,
                "future_onset_epoch": onset,
                "eligible_positive_rows": len(event),
                "alerted_positive_rows": len(alerts),
                "anticipation_detected": detected,
                "first_alert_epoch": first_alert_epoch,
                "anticipation_seconds": lead
            })

        evaluation_frames.append(frame)

        result = evaluate(
            evaluated["target"],
            evaluated["calibrated_probability"],
            evaluated["prediction"]
        )

        print(
            f"{variant:10s} | "
            f"n={len(evaluated)} | "
            f"precision={result['precision']:.4f} | "
            f"recall={result['recall']:.4f} | "
            f"F1={result['f1']:.4f} | "
            f"F2={result['f2']:.4f} | "
            f"AP={result['average_precision']:.4f}"
        )

# ==================================================
# 9. CONSOLIDATE SCIENTIFIC RESULTS
# ==================================================

metrics = pd.DataFrame(metric_rows)
coverage = pd.DataFrame(coverage_rows)
reliability = pd.DataFrame(reliability_rows)
events = pd.DataFrame(event_rows)

evaluation = pd.concat(
    evaluation_frames,
    ignore_index=True
)

onsets = pd.concat(
    onset_frames,
    ignore_index=True
)

assert len(coverage) == 6
assert not events.empty

assert not evaluation.duplicated(
    KEYS + ["horizon_seconds", "variant"]
).any()

assert evaluation["target"].notna().sum() == 10842

assert not set(
    evaluation["run_id"]
).intersection(cal_runs)

global_metrics = metrics[
    metrics["scope"].eq("global")
].copy()

assert len(global_metrics) == 15

final_metrics = global_metrics[
    global_metrics["decision_mode"].isin(
        ["calibrated", "always_negative"]
    )
].copy()

assert len(final_metrics) == 9

# Event-level results use target-associated onsets,
# not all critical episodes in the experiment.

event_summary = events.groupby(
    ["horizon_seconds", "variant"]
).agg(
    eligible_onsets=("anticipation_detected", "size"),
    anticipated_onsets=("anticipation_detected", "sum"),
    event_recall=("anticipation_detected", "mean"),
    mean_anticipation_seconds=("anticipation_seconds", "mean"),
    median_anticipation_seconds=("anticipation_seconds", "median")
).reset_index()

event_by_scenario = events.groupby(
    ["horizon_seconds", "variant", "scenario"]
).agg(
    eligible_onsets=("anticipation_detected", "size"),
    anticipated_onsets=("anticipation_detected", "sum"),
    event_recall=("anticipation_detected", "mean"),
    mean_anticipation_seconds=("anticipation_seconds", "mean")
).reset_index()

assert len(event_summary) == 6

# Ensure both variants are compared on identical onsets.

for horizon in HORIZONS:

    subset = events[
        events["horizon_seconds"].eq(horizon)
    ]

    event_keys = [
        "run_id", "service", "future_onset_epoch"
    ]

    standard = subset[
        subset["variant"].eq("standard")
    ][event_keys].sort_values(
        event_keys
    ).reset_index(drop=True)

    balanced = subset[
        subset["variant"].eq("balanced")
    ][event_keys].sort_values(
        event_keys
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        standard, balanced
    )

# ==================================================
# 10. EXPORT RESULTS FOR THE SCIENTIFIC REPORT
# ==================================================

tables = {
    "evaluation_metrics.csv": metrics,
    "evaluation_global_metrics.csv": global_metrics,
    "evaluation_final_metrics.csv": final_metrics,
    "evaluation_coverage.csv": coverage,
    "evaluation_reliability_bins.csv": reliability,
    "evaluation_event_details.csv": events,
    "evaluation_event_summary.csv": event_summary,
    "evaluation_events_by_scenario.csv": event_by_scenario
}

for filename, table in tables.items():
    table.to_csv(OUT / filename, index=False)

evaluation.to_parquet(
    OUT / "evaluation_predictions.parquet",
    index=False
)

onsets.to_parquet(
    OUT / "evaluation_positive_onset_mapping.parquet",
    index=False
)

# ==================================================
# 11. SCIENTIFIC REPORT DOCUMENT
# ==================================================

lines = [
    "# K09 - Logistic Regression evaluation",
    "",
    "## Protocol",
    "",
    "- Twelve evaluation runs, disjoint from calibration.",
    "- Six trained and calibrated classifiers.",
    "- Same labelled observations for both LR variants.",
    "- Majority baseline with Train prevalence.",
    "- Comparison of raw 0.5 and calibrated decisions.",
    "- No models or thresholds modified.",
    "",
    "## Final observation-level metrics",
    "",
    "| Horizon | Variant | Precision | Recall | F1 | F2 | ROC-AUC | AP | Brier |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|"
]

for r in final_metrics.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.variant} | "
        f"{r.precision:.4f} | "
        f"{r.recall:.4f} | "
        f"{r.f1:.4f} | "
        f"{r.f2:.4f} | "
        f"{r.roc_auc:.4f} | "
        f"{r.average_precision:.4f} | "
        f"{r.brier_score:.5f} |"
    )

lines.extend([
    "",
    "## Event-level anticipation",
    "",
    "| Horizon | Variant | Anticipated onsets | Mean lead (s) | Median lead (s) |",
    "|---|---|---:|---:|---:|"
])

for r in event_summary.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.variant} | "
        f"{int(r.anticipated_onsets)}/{int(r.eligible_onsets)} | "
        f"{r.mean_anticipation_seconds:.2f} | "
        f"{r.median_anticipation_seconds:.2f} |"
    )

lines.extend([
    "",
    "## Scientific limitations",
    "",
    "- Only currently eligible states receive predictions.",
    "- Unknown future targets are not treated as negatives.",
    "- No separate feature-completeness rejection rule.",
    "- Event results concern target-associated onsets only.",
    "- Lead times concern successfully anticipated onsets.",
    "- Five-minute targets exclude S01, S02 and S06.",
    "- Probabilities refer to simulated critical states, not real failures.",
    "- Evaluation remains part of model development.",
    "- The final Test partition remains locked.",
    ""
])

report_path = Path(
    "docs/k09_logistic_regression_evaluation.md"
)

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

# ==================================================
# 12. FINAL AUDIT
# ==================================================

summary = {
    "status": "passed",
    "partition": "validation_evaluation",
    "evaluation_runs": len(eval_runs),
    "calibration_evaluation_disjoint": True,
    "evaluated_models": 6,
    "known_target_evaluations": 10842,
    "validation_split_sha256": split_hash,
    "event_protocol": "first_confirmed_onset_associated_with_positive_target",
    "models_refitted": False,
    "thresholds_modified": False,
    "test_accessed": False,
    "report": str(report_path)
}

with open(
    OUT / "evaluation_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

# ==================================================
# 13. PRINT ALL MAIN SCIENTIFIC RESULTS
# ==================================================

print("\n=== FINAL CLASSIFICATION METRICS ===")

print(
    final_metrics[
        [
            "horizon_seconds", "variant",
            "rows", "tp", "tn", "fp", "fn",
            "precision", "recall", "f1", "f2",
            "roc_auc", "average_precision",
            "false_positive_rate", "brier_score"
        ]
    ].round(5).to_string(index=False)
)

print("\n=== BEFORE VS AFTER CALIBRATION ===")

print(
    global_metrics[
        global_metrics["variant"].ne("majority")
    ][
        [
            "horizon_seconds", "variant",
            "decision_mode", "precision",
            "recall", "f2", "brier_score", "log_loss"
        ]
    ].round(5).to_string(index=False)
)

print("\n=== OPERATIONAL COVERAGE ===")

print(
    coverage.round(4).to_string(index=False)
)

print("\n=== EVENT-LEVEL ANTICIPATION ===")

print(
    event_summary.round(4).to_string(index=False)
)

print("\n=== ANTICIPATION BY SCENARIO ===")

print(
    event_by_scenario.round(4).to_string(index=False)
)

print("\n=== NORMAL SCENARIO S01 ===")

normal = metrics[
    metrics["scope"].eq("scenario")
    & metrics["group"].eq("S01")
    & metrics["decision_mode"].eq("calibrated")
]

print(
    normal[
        [
            "horizon_seconds", "variant",
            "rows", "positive", "fp",
            "false_positive_rate"
        ]
    ].round(5).to_string(index=False)
)

print("\n=== SCIENTIFIC SAFEGUARDS ===")
print("Evaluation experiments: 12")
print("Models evaluated: 6")
print("Known-target evaluations: 10842")
print("Calibration/evaluation disjoint: True")
print("Models refitted: False")
print("Thresholds modified: False")
print("Test accessed: False")
print("Report:", report_path)

print("\nLOGISTIC REGRESSION SCIENTIFIC EVALUATION: PASS")
