from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/iforest")

KEYS = ["run_id", "epoch", "service"]

FAULT_SCENARIOS = ["S03", "S04", "S05", "S06"]

print("=== ISOLATION FOREST SCIENTIFIC EVALUATION ===")

# 1. Verify calibration

with open(
    OUT / "calibrated_thresholds.json",
    encoding="utf-8"
) as f:
    calibration = json.load(f)

assert calibration["status"] == "passed"
assert calibration["calibrated_models"] == 12

# 2. Load validation scores and experimental annotations

scores = pd.read_parquet(
    OUT / "validation_anomaly_scores.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_validation.parquet"
)

assert len(scores) == 18144
assert not scores.duplicated(KEYS + ["cohort"]).any()
assert not states.duplicated(KEYS).any()

data = scores.merge(
    states[KEYS + ["root_injected_here"]],
    on=KEYS,
    how="left",
    validate="many_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(columns="_merge")

assert data["run_id"].nunique() == 24
assert data["root_injected_here"].isin([0, 1]).all()

assert (
    data["anomaly_alert"].notna()
    == data["quality_ok"]
).all()

# Verify that both cohorts evaluate identical observations

main_quality = data[
    data["cohort"].eq("main")
].set_index(KEYS)["quality_ok"].sort_index()

strict_quality = data[
    data["cohort"].eq("strict")
].set_index(KEYS)["quality_ok"].sort_index()

pd.testing.assert_series_equal(
    main_quality,
    strict_quality
)

# 3. Construct independent experimental ground truth

normal_context = (
    data["injection_active"].eq(0)
    & (
        data["phase"].eq("baseline")
        |
        (
            data["scenario"].eq("S01")
            & data["phase"].isin([
                "observation", "recovery"
            ])
        )
    )
)

direct_fault = (
    data["scenario"].isin(FAULT_SCENARIOS)
    & data["phase"].eq("incident")
    & data["injection_active"].eq(1)
    & data["root_injected_here"].eq(1)
)

assert not (normal_context & direct_fault).any()

data["ground_truth"] = pd.Series(
    pd.NA,
    index=data.index,
    dtype="Int64"
)

data.loc[normal_context, "ground_truth"] = 0
data.loc[direct_fault, "ground_truth"] = 1

# Exclude calibration observations from evaluation

data.loc[
    data["calibration_row"],
    "ground_truth"
] = pd.NA

data["evaluation_role"] = "unlabelled_context"

data.loc[
    data["ground_truth"].eq(0).fillna(False),
    "evaluation_role"
] = "normal_reference"

data.loc[
    data["ground_truth"].eq(1).fillna(False),
    "evaluation_role"
] = "direct_fault"

data.loc[
    data["calibration_row"],
    "evaluation_role"
] = "calibration_excluded"

print("\n--- EVALUATION CORPUS ---")

print(
    data.groupby(
        ["cohort", "evaluation_role"]
    ).size().to_string()
)

# 4. Calculate classification metrics

def divide(a, b):
    return float(a / b) if b else np.nan


def evaluate(frame):

    labelled = frame[
        frame["ground_truth"].notna()
    ].copy()

    scored = labelled[
        labelled["quality_ok"]
    ].copy()

    y = scored["ground_truth"].astype(int)
    pred = scored["anomaly_alert"].astype(int)

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    assert tp + tn + fp + fn == len(scored)

    all_positive = int(
        labelled["ground_truth"].eq(1).sum()
    )

    all_negative = int(
        labelled["ground_truth"].eq(0).sum()
    )

    abstained_positive = all_positive - tp - fn
    abstained_negative = all_negative - tn - fp

    return {
        "labelled_rows": len(labelled),
        "scored_rows": len(scored),
        "abstained_rows": len(labelled) - len(scored),
        "positive_rows": all_positive,
        "negative_rows": all_negative,
        "abstained_positive": abstained_positive,
        "abstained_negative": abstained_negative,
        "coverage": divide(len(scored), len(labelled)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "specificity": divide(tn, tn + fp),
        "false_positive_rate": divide(fp, fp + tn),
        "operational_recall": divide(tp, all_positive),
        "positive_coverage": divide(tp + fn, all_positive),
        "negative_coverage": divide(tn + fp, all_negative)
    }


metric_rows = []

# 5. Global, service and scenario evaluations

for cohort in ["main", "strict"]:

    subset = data[data["cohort"].eq(cohort)]

    metric_rows.append({
        "cohort": cohort,
        "scope": "global",
        "group": "all",
        **evaluate(subset)
    })

    for service, frame in subset.groupby("service"):

        metric_rows.append({
            "cohort": cohort,
            "scope": "service",
            "group": service,
            **evaluate(frame)
        })

    for scenario, frame in subset.groupby("scenario"):

        metric_rows.append({
            "cohort": cohort,
            "scope": "scenario",
            "group": scenario,
            **evaluate(frame)
        })

    for phase, frame in subset.groupby("phase"):

        metric_rows.append({
            "cohort": cohort,
            "scope": "phase",
            "group": phase,
            **evaluate(frame)
        })

metrics = pd.DataFrame(metric_rows)

# 6. Event-level detection and detection delay

event_rows = []

positives = data[
    data["ground_truth"].eq(1).fillna(False)
]

for keys, frame in positives.groupby(
    ["cohort", "run_id", "scenario", "service"]
):

    cohort, run_id, scenario, service = keys

    frame = frame.sort_values("epoch")

    first_injection_sample = int(frame["epoch"].min())

    alerts = frame[
        frame["anomaly_alert"].eq(1).fillna(False)
    ]

    detected = not alerts.empty

    first_alert = (
        int(alerts["epoch"].min())
        if detected else None
    )

    delay = (
        first_alert - first_injection_sample
        if detected else None
    )

    assert delay is None or delay >= 0

    event_rows.append({
        "cohort": cohort,
        "run_id": run_id,
        "scenario": scenario,
        "service": service,
        "positive_rows": len(frame),
        "scored_rows": int(frame["quality_ok"].sum()),
        "detected": detected,
        "first_injection_sample_epoch": first_injection_sample,
        "first_alert_epoch": first_alert,
        "detection_delay_seconds": delay
    })

events = pd.DataFrame(event_rows)

assert not events.empty

assert not events.duplicated(
    ["cohort", "run_id", "service"]
).any()

for cohort in ["main", "strict"]:

    cohort_events = events[
        events["cohort"].eq(cohort)
    ]

    assert cohort_events["run_id"].nunique() == 16
    assert len(cohort_events) == 16

    assert cohort_events.groupby(
        "scenario"
    )["run_id"].nunique().eq(4).all()

event_summary = events.groupby(
    ["cohort", "scenario"]
).agg(
    events=("detected", "size"),
    detected=("detected", "sum"),
    mean_delay_seconds=("detection_delay_seconds", "mean"),
    median_delay_seconds=("detection_delay_seconds", "median")
).reset_index()

event_summary["event_recall"] = (
    event_summary["detected"]
    / event_summary["events"]
)

# 7. Analyse quality and alerts in all contexts

data["alert_observed"] = (
    data["anomaly_alert"].eq(1).fillna(False)
)

context = data.groupby(
    ["cohort", "scenario", "phase", "service"]
).agg(
    rows=("run_id", "size"),
    scored=("quality_ok", "sum"),
    alerts=("alert_observed", "sum")
).reset_index()

context["abstained"] = (
    context["rows"] - context["scored"]
)

context["coverage"] = (
    context["scored"] / context["rows"]
)

context["alert_rate_when_scored"] = (
    context["alerts"]
    / context["scored"].replace(0, np.nan)
)

# 8. Export evaluation evidence

metrics.to_csv(
    OUT / "evaluation_metrics.csv",
    index=False
)

events.to_csv(
    OUT / "event_detection_details.csv",
    index=False
)

event_summary.to_csv(
    OUT / "event_detection_summary.csv",
    index=False
)

context.to_csv(
    OUT / "context_alert_analysis.csv",
    index=False
)

data[
    KEYS + [
        "cohort", "scenario", "phase",
        "root_injected_here", "injection_active",
        "ground_truth", "evaluation_role",
        "calibration_row",
        "quality_ok", "anomaly_score",
        "threshold", "anomaly_alert"
    ]
].to_parquet(
    OUT / "evaluation_annotated_scores.parquet",
    index=False
)

# 9. Display scientific results

global_metrics = metrics[
    metrics["scope"].eq("global")
]

print("\n=== GLOBAL CLASSIFICATION METRICS ===")

print(
    global_metrics[
        [
            "cohort", "labelled_rows",
            "scored_rows", "abstained_rows",
            "tp", "tn", "fp", "fn",
            "precision", "recall", "f1",
            "false_positive_rate",
            "operational_recall", "coverage"
        ]
    ].round(4).to_string(index=False)
)

print("\n=== METRICS BY MICROSERVICE ===")

print(
    metrics.loc[
        metrics["scope"].eq("service"),
        [
            "cohort", "group",
            "positive_rows", "negative_rows",
            "precision", "recall", "f1",
            "operational_recall", "coverage"
        ]
    ].round(4).to_string(index=False)
)

print("\n=== EVENT DETECTION BY SCENARIO ===")

print(
    event_summary.round(4).to_string(index=False)
)

print("\n=== GLOBAL EVENT DETECTION ===")

print(
    events.groupby("cohort").agg(
        events=("detected", "size"),
        detected=("detected", "sum"),
        event_recall=("detected", "mean"),
        mean_delay_seconds=(
            "detection_delay_seconds", "mean"
        ),
        median_delay_seconds=(
            "detection_delay_seconds", "median"
        )
    ).round(4).to_string()
)

print("\n=== QUALITY BY MICROSERVICE ===")

quality_summary = context.groupby(
    ["cohort", "service"]
)[["rows", "scored", "abstained"]].sum()

quality_summary["coverage"] = (
    quality_summary["scored"]
    / quality_summary["rows"]
)

print(quality_summary.round(4).to_string())

print("\n=== SCIENTIFIC SAFEGUARDS ===")
print("Calibration observations excluded: True")
print("Identical evaluation masks: True")
print("Experimental ground truth: True")
print("Models refitted: False")
print("Thresholds modified: False")
print("Test accessed: False")

print("\nISOLATION FOREST SCIENTIFIC EVALUATION: PASS")
