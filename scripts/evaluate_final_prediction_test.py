from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

BASE = Path("data/processed/banking")
OUT = Path("results/validation/k11")
FIG = Path("results/figures/k11")

FIG.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit",
]

manifest = json.loads(
    (OUT / "selected_models.json").read_text(
        encoding="utf-8"
    )
)

features = pd.read_parquet(
    BASE / "features_test.parquet"
)

labels = pd.read_parquet(
    BASE / "prediction_labels_operational_test.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_test.parquet"
)

data = features.merge(
    labels,
    on=KEYS,
    validate="one_to_one",
)

assert len(data) == 9654
assert data.run_id.nunique() == 23

reports = []
event_reports = []
prediction_tables = []

print("=== FINAL PREDICTION TEST ===")

for item in manifest["models"]:

    horizon = item["horizon_seconds"]
    algorithm = item["algorithm"]

    print(f"\n=== {horizon}s | {algorithm.upper()} ===")

    artifact = joblib.load(item["artifact"])

    target = artifact["target"]
    threshold = artifact["decision_threshold"]

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    calibrator = artifact["probability_calibrator"]

    eligible = data.current_state_eligible.eq(True)

    scored = data.loc[eligible].copy()

    X = preprocessor.transform(
        scored[artifact["input_features"]]
    )

    if algorithm == "logistic_regression":

        calibration_input = model.decision_function(
            X
        ).reshape(-1, 1)

    else:

        raw = model.predict_proba(X)[:, 1]

        raw = np.clip(raw, 1e-6, 1 - 1e-6)

        calibration_input = np.log(
            raw / (1 - raw)
        ).reshape(-1, 1)

    scored["probability"] = calibrator.predict_proba(
        calibration_input
    )[:, 1]

    scored["prediction"] = (
        scored.probability >= threshold
    ).astype(int)

    known = scored[
        scored[target].isin([0, 1])
    ].copy()

    assert len(known) == data[target].isin([0, 1]).sum()

    y = known[target].astype(int)
    pred = known.prediction
    prob = known.probability

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    report = {
        "horizon_seconds": horizon,
        "algorithm": algorithm,
        "experiments": data.run_id.nunique(),
        "evaluated_rows": len(known),
        "threshold": threshold,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "f2": fbeta_score(y, pred, beta=2),
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(
            y, prob
        ),
        "false_positive_rate": fp / (fp + tn),
        "brier_score": brier_score_loss(y, prob),
        "inference_coverage": len(scored) / len(data),
        "label_coverage": len(known) / len(data),
        "validation_f2": item["validation_f2"],
    }

    reports.append(report)

    # Event anticipation using the same
    # three-consecutive-sample definition.

    timeline = data[KEYS + [target]].merge(
        states[KEYS + CRITERIA],
        on=KEYS,
        validate="one_to_one",
    )

    timeline = timeline.merge(
        scored[KEYS + ["prediction"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    event_records = []

    for (run, service), group in timeline.groupby(
        ["run_id", "service"]
    ):

        group = group.sort_values("epoch")

        epochs = group.epoch.to_numpy()

        assert np.all(np.diff(epochs) == 10)

        values = group[CRITERIA].to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        definite = (
            (values[:-2] == 1)
            & (values[1:-1] == 1)
            & (values[2:] == 1)
        ).any(axis=1)

        positive_indices = np.flatnonzero(
            group[target].eq(1).to_numpy()
        )

        for i in positive_indices:

            future = np.flatnonzero(
                definite[
                    i + 1:i + horizon // 10 + 1
                ]
            )

            assert len(future) > 0

            onset = epochs[i + 1 + future[0]]

            event_records.append({
                "run_id": run,
                "service": service,
                "onset_epoch": onset,
                "lead_seconds": onset - epochs[i],
                "prediction": group.iloc[i]["prediction"],
            })

    events = pd.DataFrame(event_records)

    assert len(events) == int(y.sum())

    event_keys = [
        "run_id", "service", "onset_epoch"
    ]

    total = events.groupby(event_keys).ngroups

    anticipated = events[
        events.prediction == 1
    ].groupby(event_keys)["lead_seconds"].max()

    event_reports.append({
        "horizon_seconds": horizon,
        "algorithm": algorithm,
        "eligible_events": total,
        "anticipated_events": len(anticipated),
        "event_recall": len(anticipated) / total,
        "mean_anticipation_seconds": anticipated.mean(),
        "median_anticipation_seconds": anticipated.median(),
    })

    prediction_table = scored[
        KEYS + [
            "scenario",
            target,
            "probability",
            "prediction",
        ]
    ].copy()

    prediction_table = prediction_table.rename(
        columns={target: "target"}
    )

    prediction_table["algorithm"] = algorithm
    prediction_table["horizon_seconds"] = horizon

    prediction_tables.append(prediction_table)

    print(f"Rows evaluated: {len(known)}")
    print(f"Threshold: {threshold:.5f}")

    for metric in [
        "precision", "recall", "f1", "f2",
        "roc_auc", "average_precision",
        "false_positive_rate",
    ]:
        print(f"{metric}: {report[metric]:.5f}")

final = pd.DataFrame(reports)
events = pd.DataFrame(event_reports)

final.to_csv(
    OUT / "final_test_metrics.csv",
    index=False,
)

events.to_csv(
    OUT / "final_test_events.csv",
    index=False,
)

pd.concat(
    prediction_tables,
    ignore_index=True,
).to_parquet(
    OUT / "final_test_predictions.parquet",
    index=False,
)

# One figure for the final report.

plot = final.set_index("horizon_seconds")[
    ["precision", "recall", "f2"]
]

plot.index = ["1 min", "3 min", "5 min"]

ax = plot.plot(
    kind="bar",
    figsize=(9, 5),
    color=["#2563eb", "#059669", "#7c3aed"],
)

ax.set_title("Performances finales sur le jeu de test")
ax.set_ylabel("Score")
ax.set_xlabel("Horizon de prediction")
ax.set_ylim(0, 1.1)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3)

plt.tight_layout()

plt.savefig(
    FIG / "final_test_performance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    FIG / "final_test_performance.svg",
    bbox_inches="tight",
)

plt.close()

print("\n=== FINAL TEST METRICS ===")
print(final.round(5).to_string(index=False))

print("\n=== FINAL EVENT ANTICIPATION ===")
print(events.round(4).to_string(index=False))

summary = {
    "status": "passed",
    "test_experiments": 23,
    "excluded_experiments": 1,
    "test_observations": 9654,
    "models_evaluated": len(final),
    "models_refitted": False,
    "thresholds_modified": False,
    "test_accessed": True,
}

(OUT / "final_test_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n=== SAFEGUARDS ===")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nFINAL PREDICTION TEST: PASS")
