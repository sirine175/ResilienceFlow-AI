from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
SOURCE = Path("results/validation/iforest")
OUT = Path("results/validation/e1_comparison")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

METHODS = ["thresholds", "iforest_main", "iforest_strict"]

print("=== E1: THRESHOLDS VS ISOLATION FOREST ===")

# 1. Load validation results only

scores = pd.read_parquet(
    SOURCE / "evaluation_annotated_scores.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_validation.parquet"
)

assert len(scores) == 18144
assert not scores.duplicated(KEYS + ["cohort"]).any()
assert not states.duplicated(KEYS).any()

main = scores[
    scores["cohort"].eq("main")
].set_index(KEYS).sort_index()

strict = scores[
    scores["cohort"].eq("strict")
].set_index(KEYS).sort_index()

assert len(main) == len(strict) == 9072
assert main.index.equals(strict.index)

for col in [
    "ground_truth", "scenario",
    "phase", "calibration_row"
]:
    pd.testing.assert_series_equal(
        main[col], strict[col]
    )

data = main[
    [
        "ground_truth",
        "scenario",
        "phase",
        "calibration_row"
    ]
].copy()

data["iforest_main"] = main["anomaly_alert"]
data["iforest_strict"] = strict["anomaly_alert"]

data = data.reset_index()

data = data.merge(
    states[KEYS + CRITERIA],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(columns="_merge")

assert len(data) == 9072

# 2. Classical threshold baseline
# Three-state logic:
# 1 = at least one known threshold violation
# 0 = all criteria known and negative
# NA = insufficient evidence

criteria = data[CRITERIA]

for col in CRITERIA:
    assert criteria[col].dropna().isin([0, 1]).all()

known_hit = (
    criteria.eq(1)
    .fillna(False)
    .any(axis=1)
)

all_negative = (
    criteria.eq(0)
    .fillna(False)
    .all(axis=1)
)

assert not (known_hit & all_negative).any()

data["thresholds"] = pd.Series(
    pd.NA,
    index=data.index,
    dtype="Int64"
)

data.loc[known_hit, "thresholds"] = 1
data.loc[all_negative, "thresholds"] = 0

# 3. Evaluation corpus

labelled = data[
    data["ground_truth"].notna()
    & ~data["calibration_row"]
].copy()

assert len(labelled) == 3192
assert labelled["ground_truth"].eq(1).sum() == 744
assert labelled["ground_truth"].eq(0).sum() == 2448

labelled["common_mask"] = (
    labelled[METHODS].notna().all(axis=1)
)

print("\n--- EVALUATION COVERAGE ---")
print("Labelled observations:", len(labelled))
print("Common evaluable observations:",
      int(labelled["common_mask"].sum()))

for method in METHODS:
    print(
        method,
        "available:", int(labelled[method].notna().sum()),
        "abstained:", int(labelled[method].isna().sum())
    )

# 4. Classification metrics

def divide(a, b):
    return float(a / b) if b else np.nan


def evaluate(frame, method, protocol):

    if protocol == "common":
        mask = frame["common_mask"]
    else:
        mask = frame[method].notna()

    evaluated = frame.loc[mask]

    y = evaluated["ground_truth"].astype(int)
    p = evaluated[method].astype(int)

    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())

    positives = int(frame["ground_truth"].eq(1).sum())
    negatives = int(frame["ground_truth"].eq(0).sum())

    assert tp + tn + fp + fn == len(evaluated)

    return {
        "rows": len(frame),
        "evaluated": len(evaluated),
        "excluded_or_abstained": len(frame) - len(evaluated),
        "positive_rows": positives,
        "negative_rows": negatives,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2*tp, 2*tp + fp + fn),
        "false_positive_rate": divide(fp, fp + tn),
        "coverage": divide(len(evaluated), len(frame)),
        "recall_over_all_positives": divide(tp, positives)
    }


metric_rows = []

for protocol in ["common", "operational"]:

    for method in METHODS:

        metric_rows.append({
            "protocol": protocol,
            "method": method,
            "scope": "global",
            "group": "all",
            **evaluate(labelled, method, protocol)
        })

        for scope in ["scenario", "service"]:

            for group, frame in labelled.groupby(scope):

                metric_rows.append({
                    "protocol": protocol,
                    "method": method,
                    "scope": scope,
                    "group": group,
                    **evaluate(frame, method, protocol)
                })

metrics = pd.DataFrame(metric_rows)

# 5. Event-level detection

positive = labelled[
    labelled["ground_truth"].eq(1)
].copy()

event_rows = []

for protocol in ["common", "operational"]:

    for method in METHODS:

        for keys, frame in positive.groupby(
            ["run_id", "scenario", "service"]
        ):

            run_id, scenario, service = keys

            frame = frame.sort_values("epoch")

            onset = int(frame["epoch"].min())

            if protocol == "common":
                eligible = frame["common_mask"]
            else:
                eligible = frame[method].notna()

            alerted = frame[
                eligible
                & frame[method].eq(1).fillna(False)
            ]

            detected = not alerted.empty

            first_alert = (
                int(alerted["epoch"].min())
                if detected else None
            )

            delay = (
                first_alert - onset
                if detected else None
            )

            assert delay is None or delay >= 0

            event_rows.append({
                "protocol": protocol,
                "method": method,
                "run_id": run_id,
                "scenario": scenario,
                "service": service,
                "event_rows": len(frame),
                "evaluable_rows": int(eligible.sum()),
                "detected": detected,
                "detection_delay_seconds": delay
            })

events = pd.DataFrame(event_rows)

assert len(events) == 96

assert events.groupby(
    ["protocol", "method"]
).size().eq(16).all()

event_summary = events.groupby(
    ["protocol", "method"]
).agg(
    events=("detected", "size"),
    detected=("detected", "sum"),
    event_recall=("detected", "mean"),
    mean_delay_seconds=("detection_delay_seconds", "mean"),
    median_delay_seconds=("detection_delay_seconds", "median")
).reset_index()

scenario_summary = events.groupby(
    ["protocol", "method", "scenario"]
).agg(
    events=("detected", "size"),
    detected=("detected", "sum"),
    event_recall=("detected", "mean"),
    mean_delay_seconds=("detection_delay_seconds", "mean"),
    median_delay_seconds=("detection_delay_seconds", "median")
).reset_index()

# 6. Scientific controls

global_metrics = metrics[
    metrics["scope"].eq("global")
].copy()

common = global_metrics[
    global_metrics["protocol"].eq("common")
]

assert common["evaluated"].nunique() == 1
assert not labelled["calibration_row"].any()

# Verify previous IF operational evaluation

expected_tp = {
    "iforest_main": 428,
    "iforest_strict": 528
}

for method, expected in expected_tp.items():

    row = global_metrics[
        global_metrics["method"].eq(method)
        & global_metrics["protocol"].eq("operational")
    ]

    assert int(row["tp"].iloc[0]) == expected

# 7. Export results

metrics.to_csv(
    OUT / "comparison_metrics.csv",
    index=False
)

events.to_csv(
    OUT / "comparison_event_details.csv",
    index=False
)

event_summary.to_csv(
    OUT / "comparison_event_summary.csv",
    index=False
)

scenario_summary.to_csv(
    OUT / "comparison_by_scenario.csv",
    index=False
)

labelled.to_parquet(
    OUT / "comparison_annotated_observations.parquet",
    index=False
)

summary = {
    "status": "passed",
    "experiment": "E1",
    "partition": "validation",
    "methods": METHODS,
    "protocols": ["common", "operational"],
    "labelled_observations": len(labelled),
    "common_observations": int(
        labelled["common_mask"].sum()
    ),
    "positive_observations": 744,
    "negative_observations": 2448,
    "events_per_method": 16,
    "baseline_rule": "instantaneous OR of four criteria",
    "unknown_criteria_preserved": True,
    "calibration_rows_excluded": True,
    "thresholds_modified": False,
    "models_refitted": False,
    "test_accessed": False
}

with open(
    OUT / "comparison_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

# 8. Save report-ready tables

report_lines = [
    "# E1 - Classical thresholds vs Isolation Forest",
    "",
    "Partition: Validation",
    "",
    "Results are development-stage estimates.",
    "Test remains locked.",
    "",
    "## Observation-level results",
    "",
    "| Protocol | Method | Precision | Recall | F1 | FPR | Coverage |",
    "|---|---|---:|---:|---:|---:|---:|"
]

for row in global_metrics.itertuples():

    report_lines.append(
        f"| {row.protocol} | {row.method} | "
        f"{row.precision:.2%} | {row.recall:.2%} | "
        f"{row.f1:.2%} | {row.false_positive_rate:.2%} | "
        f"{row.coverage:.2%} |"
    )

report_lines.extend([
    "",
    "## Event-level results",
    "",
    "| Protocol | Method | Detected | Mean delay (s) | Median delay (s) |",
    "|---|---|---:|---:|---:|"
])

for row in event_summary.itertuples():

    report_lines.append(
        f"| {row.protocol} | {row.method} | "
        f"{row.detected}/{row.events} | "
        f"{row.mean_delay_seconds:.2f} | "
        f"{row.median_delay_seconds:.2f} |"
    )

report_lines.extend([
    "",
    "## Scientific limitations",
    "",
    "- Experimental injection labels are not absolute anomaly labels.",
    "- Indirectly affected services are not binary ground truth.",
    "- Delays start at the first observed injection sample.",
    "- Delay statistics concern detected events only.",
    "- Temporal observations are correlated.",
    "- Validation runs are not a fully independent final test.",
    "- The baseline uses instantaneous thresholds without persistence."
])

(OUT / "e1_report_tables.md").write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8"
)

# 9. Final results

print("\n=== GLOBAL CLASSIFICATION COMPARISON ===")

print(
    global_metrics[
        [
            "protocol", "method", "evaluated",
            "tp", "tn", "fp", "fn",
            "precision", "recall", "f1",
            "false_positive_rate", "coverage",
            "recall_over_all_positives"
        ]
    ].round(4).to_string(index=False)
)

print("\n=== GLOBAL EVENT COMPARISON ===")

print(
    event_summary.round(4).to_string(index=False)
)

print("\n=== EVENT COMPARISON BY SCENARIO ===")

print(
    scenario_summary.round(4).to_string(index=False)
)

print("\n=== SCIENTIFIC SAFEGUARDS ===")
print("Calibration rows excluded: True")
print("Unknown decisions preserved: True")
print("Identical experimental events: True")
print("Models refitted: False")
print("Thresholds modified: False")
print("Test accessed: False")

print("\nOutput directory:", OUT)
print("E1 SCIENTIFIC COMPARISON: PASS")
