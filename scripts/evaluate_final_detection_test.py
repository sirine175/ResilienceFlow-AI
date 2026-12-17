from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/k11")
MODEL_DIR = Path("models/iforest/trained")

KEYS = ["run_id", "epoch", "service"]

services = [
    "account", "auth", "customer",
    "notification", "payment", "transfer"
]

calibration = json.loads(
    Path(
        "results/validation/iforest/"
        "calibrated_thresholds.json"
    ).read_text(encoding="utf-8")
)

assert calibration["status"] == "passed"

audit = pd.read_csv(
    OUT / "test_quality_audit.csv"
)

valid_runs = set(
    audit.loc[audit.valid, "run_id"]
)

X = pd.read_parquet(
    BASE / "features_test.parquet"
)

L = pd.read_parquet(
    BASE / "labels_test.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_test.parquet"
)

X = X[X.run_id.isin(valid_runs)]

data = X.merge(
    L[KEYS + ["phase", "injection_active"]],
    on=KEYS,
    validate="one_to_one",
).merge(
    states[KEYS + ["root_injected_here"]],
    on=KEYS,
    validate="one_to_one",
)

data["scenario"] = data.run_id.str.split("_").str[0]

assert len(data) == 9654
assert data.run_id.nunique() == 23

print("=== FINAL ISOLATION FOREST TEST ===")

frames = []

for service in services:

    path = MODEL_DIR / f"{service}_strict_iforest.joblib"

    artifact = joblib.load(path)

    info = calibration["thresholds"]["strict"][service]

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == info["model_sha256"]

    threshold = info["threshold"]

    frame = data[
        data.service == service
    ].copy()

    raw = frame[artifact["features"]].astype(float)

    current_metrics = [
        col for col in artifact["features"]
        if "_60s_" not in col
    ]

    quality_ok = (
        frame.availability.eq(1)
        & frame.cpu_percent_60s_coverage.ge(
            calibration["minimum_cpu_history"]
        )
        & raw.notna().mean(axis=1).ge(
            calibration["minimum_feature_completeness"]
        )
        & (~np.isinf(raw.to_numpy())).all(axis=1)
        & raw[current_metrics].notna().all(axis=1)
    ).fillna(False)

    frame["quality_ok"] = quality_ok
    frame["anomaly_score"] = np.nan
    frame["anomaly_alert"] = np.nan
    frame["threshold"] = threshold

    if quality_ok.any():

        matrix = artifact["imputer"].transform(
            raw.loc[quality_ok]
        )

        assert np.isfinite(matrix).all()

        scores = -artifact["model"].score_samples(
            matrix
        )

        frame.loc[
            quality_ok, "anomaly_score"
        ] = scores

        frame.loc[
            quality_ok, "anomaly_alert"
        ] = (scores > threshold).astype(int)

    frames.append(frame)

    print(
        f"{service:14s} | "
        f"threshold={threshold:.5f} | "
        f"scored={quality_ok.sum()} | "
        f"abstained={(~quality_ok).sum()}"
    )

data = pd.concat(frames, ignore_index=True)

normal = (
    data.injection_active.eq(0)
    & (
        data.phase.eq("baseline")
        | (
            data.scenario.eq("S01")
            & data.phase.isin(["observation", "recovery"])
        )
    )
)

fault = (
    data.scenario.isin(["S03", "S04", "S05", "S06"])
    & data.phase.eq("incident")
    & data.injection_active.eq(1)
    & data.root_injected_here.eq(1)
)

assert not (normal & fault).any()

data["ground_truth"] = np.nan
data.loc[normal, "ground_truth"] = 0
data.loc[fault, "ground_truth"] = 1

def divide(a, b):
    return a / b if b else np.nan

def evaluate(frame):

    labelled = frame[
        frame.ground_truth.notna()
    ]

    scored = labelled[
        labelled.quality_ok
    ]

    y = scored.ground_truth
    pred = scored.anomaly_alert

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    return {
        "labelled_rows": len(labelled),
        "scored_rows": len(scored),
        "abstained_rows": len(labelled) - len(scored),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": divide(fp, fp + tn),
        "operational_recall": divide(
            tp, labelled.ground_truth.eq(1).sum()
        ),
        "coverage": divide(len(scored), len(labelled)),
    }

global_metrics = pd.DataFrame([
    evaluate(data)
])

service_metrics = pd.DataFrame([
    {"service": service, **evaluate(frame)}
    for service, frame in data.groupby("service")
])

events = []

for (run, scenario, service), frame in data[
    data.ground_truth.eq(1)
].groupby(["run_id", "scenario", "service"]):

    start = frame.epoch.min()

    alerts = frame[
        frame.anomaly_alert.eq(1)
    ]

    detected = not alerts.empty

    delay = (
        alerts.epoch.min() - start
        if detected else np.nan
    )

    events.append({
        "run_id": run,
        "scenario": scenario,
        "service": service,
        "detected": detected,
        "detection_delay_seconds": delay,
    })

events = pd.DataFrame(events)

assert len(events) == 15

event_summary = events.groupby("scenario").agg(
    events=("detected", "size"),
    detected=("detected", "sum"),
    event_recall=("detected", "mean"),
    mean_delay_seconds=("detection_delay_seconds", "mean"),
).reset_index()

print("\n=== GLOBAL DETECTION METRICS ===")
print(global_metrics.round(4).to_string(index=False))

print("\n=== METRICS BY SERVICE ===")
print(service_metrics.round(4).to_string(index=False))

print("\n=== EVENT DETECTION BY SCENARIO ===")
print(event_summary.round(4).to_string(index=False))

print("\n=== GLOBAL EVENT DETECTION ===")
print("Events:", len(events))
print("Detected:", events.detected.sum())
print("Event recall:", events.detected.mean())
print(
    "Mean delay:",
    events.detection_delay_seconds.mean()
)

global_metrics.to_csv(
    OUT / "final_detection_metrics.csv",
    index=False,
)

service_metrics.to_csv(
    OUT / "final_detection_by_service.csv",
    index=False,
)

events.to_csv(
    OUT / "final_detection_event_details.csv",
    index=False,
)

event_summary.to_csv(
    OUT / "final_detection_events.csv",
    index=False,
)

data[KEYS + [
    "scenario", "phase", "ground_truth",
    "quality_ok", "anomaly_score",
    "threshold", "anomaly_alert",
]].to_parquet(
    OUT / "final_detection_scores.parquet",
    index=False,
)

print("\n=== SAFEGUARDS ===")
print("Test experiments: 23")
print("Models refitted: False")
print("Model hashes verified: True")
print("Thresholds modified: False")
print("Test accessed: True")

print("\nFINAL DETECTION TEST: PASS")
