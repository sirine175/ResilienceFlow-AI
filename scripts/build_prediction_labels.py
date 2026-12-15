import json

from pathlib import Path
from banking_pipeline_config import SPLIT, report_name

import numpy as np
import pandas as pd


ROOT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

STEP = 10
CONSECUTIVE = 3
HORIZONS = [60, 180, 300]

KEYS = ["run_id", "epoch", "service"]

PROGRESSIVE = {"S03", "S04", "S05"}

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def classify_future(future, known_event, steps):

    # A documented future event is a positive label.

    if known_event:
        return 1.0, "positive"

    # Check whether a critical sequence could be
    # hidden by missing measurements.

    for start in range(steps):

        window = future[
            start:start + CONSECUTIVE
        ]

        possible = np.all(
            window != 0,
            axis=0
        )

        if possible.any():
            return np.nan, "uncertain_future"

    return 0.0, "negative"


# Independent checks of the labelling rule.

zeros = np.zeros((8, 4))

assert classify_future(
    zeros, False, 6
)[0] == 0

assert classify_future(
    zeros, True, 6
)[0] == 1

unknown = zeros.copy()
unknown[:3, 0] = np.nan

assert np.isnan(
    classify_future(unknown, False, 6)[0]
)


print("\n=== PREDICTION LABEL GENERATION ===")

features = pd.read_parquet(
    ROOT / f"features_{SPLIT}.parquet"
)

states = pd.read_parquet(
    ROOT / f"critical_states_{SPLIT}.parquet"
)

events = pd.read_csv(
    ROOT / f"critical_events_{SPLIT}.csv"
)

require(
    not features.duplicated(KEYS).any(),
    "Duplicate feature keys"
)

require(
    not states.duplicated(KEYS).any(),
    "Duplicate state keys"
)

alignment = features[KEYS].merge(
    states[KEYS],
    on=KEYS,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

require(
    alignment["_merge"].eq("both").all(),
    "Feature/state alignment failure"
)

states = states.sort_values(
    ["run_id", "service", "epoch"]
).reset_index(drop=True)

outputs = []


for (run_id, service), group in states.groupby(
    ["run_id", "service"],
    sort=False
):

    group = group.sort_values(
        "epoch"
    ).reset_index(drop=True)

    require(
        group["epoch"].diff().dropna().eq(STEP).all(),
        f"Invalid grid: {run_id}/{service}"
    )

    scenario = group["scenario"].iloc[0]

    result = group[KEYS + [
        "experiment_id"
    ]].copy()

    epochs = group["epoch"].to_numpy()

    raw = group[CRITERIA].to_numpy(
        dtype=float
    )

    active = (
        group["phase"].eq("incident")
        & group["injection_active"].eq(1)
    ).to_numpy()

    known_normal = np.all(
        raw == 0,
        axis=1
    )

    service_events = events[
        events["run_id"].eq(run_id)
        & events["service"].eq(service)
    ]

    eligible_events = service_events[
        service_events[
            "eligible_prediction_event"
        ].astype(str).str.lower().eq("true")
    ]

    onsets = eligible_events[
        "onset_epoch"
    ].to_numpy()

    # Exclude observations at or after the first
    # documented critical episode, even if censored.

    first_event = (
        service_events["onset_epoch"].min()
        if not service_events.empty
        else np.inf
    )

    for horizon in HORIZONS:

        steps = horizon // STEP

        labels = np.full(
            len(group),
            np.nan
        )

        reasons = []

        for i, t in enumerate(epochs):

            if scenario not in PROGRESSIVE:

                reasons.append(
                    "non_progressive_scenario"
                )
                continue

            if not active[i]:

                reasons.append(
                    "outside_incident"
                )
                continue

            if t >= first_event:

                reasons.append(
                    "after_first_critical_onset"
                )
                continue

            if not known_normal[i]:

                reasons.append(
                    "current_state_uncertain_or_elevated"
                )
                continue

            # Additional observations are needed
            # to confirm a critical onset at T+H.

            last_index = (
                i + steps + CONSECUTIVE - 1
            )

            if last_index >= len(group):

                reasons.append(
                    "insufficient_future"
                )
                continue

            if not active[
                i:last_index + 1
            ].all():

                reasons.append(
                    "outside_incident_followup"
                )
                continue

            future = raw[
                i + 1:last_index + 1
            ]

            known_event = bool(
                np.any(
                    (onsets > t)
                    & (onsets <= t + horizon)
                )
            )

            label, reason = classify_future(
                future,
                known_event,
                steps
            )

            labels[i] = label
            reasons.append(reason)

        result[
            f"critical_next_{horizon}s"
        ] = labels

        result[
            f"label_reason_{horizon}s"
        ] = reasons

    outputs.append(result)


targets = pd.concat(
    outputs,
    ignore_index=True
)

require(
    len(targets) == len(features),
    "Target row count mismatch"
)

require(
    not targets.duplicated(KEYS).any(),
    "Duplicate target keys"
)

summary = {}

print("\n=== TARGET DISTRIBUTION ===")

for horizon in HORIZONS:

    column = f"critical_next_{horizon}s"

    values = targets[column]

    require(
        values.dropna().isin([0, 1]).all(),
        f"Invalid target: {column}"
    )

    positives = int(values.eq(1).sum())
    negatives = int(values.eq(0).sum())
    unknown = int(values.isna().sum())

    labelled = positives + negatives

    summary[str(horizon)] = {
        "positive": positives,
        "negative": negatives,
        "unlabelled": unknown,
        "labelled": labelled,
        "positive_percent": (
            round(100 * positives / labelled, 4)
            if labelled else None
        ),
        "reasons": {
            str(k): int(v)
            for k, v in targets[
                f"label_reason_{horizon}s"
            ].value_counts().items()
        }
    }

    print(f"\nHorizon: {horizon} seconds")
    print(f"Positive: {positives}")
    print(f"Negative: {negatives}")
    print(f"Unlabelled: {unknown}")
    print(f"Usable observations: {labelled}")


# A positive at a shorter horizon cannot be a
# negative at a longer horizon if both are known.

for short, long in [(60, 180), (180, 300), (60, 300)]:

    contradictory = (
        targets[
            f"critical_next_{short}s"
        ].eq(1)
        & targets[
            f"critical_next_{long}s"
        ].eq(0)
    )

    require(
        not contradictory.any(),
        "Inconsistent prediction horizons"
    )


print("\n=== LABELS BY EXPERIMENT ===")

for experiment_id, group in targets.groupby(
    "experiment_id"
):

    print(f"\n{experiment_id}")

    for horizon in HORIZONS:

        values = group[
            f"critical_next_{horizon}s"
        ]

        print(
            f"{horizon}s | "
            f"positive={values.eq(1).sum()} | "
            f"negative={values.eq(0).sum()} | "
            f"unknown={values.isna().sum()}"
        )


destination = ROOT / f"prediction_labels_{SPLIT}.parquet"
temporary = ROOT / f"prediction_labels_{SPLIT}.parquet.tmp"

targets.to_parquet(
    temporary,
    index=False
)

temporary.replace(destination)

report = {
    "split": SPLIT,
    "observations": len(targets),
    "experiments": int(
        targets["experiment_id"].nunique()
    ),
    "horizons_seconds": HORIZONS,
    "scope": "progressive_incidents_only",
    "target": "future_critical_onset",
    "confirmation_samples": CONSECUTIVE,
    "unknown_labels_preserved": True,
    "targets_separate_from_features": True,
    "distribution": summary
}

(REPORTS / report_name("prediction_label_report.json")).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== SCIENTIFIC CHECKS ===")

print("Synthetic label tests: PASS")
print("Feature/target alignment: PASS")
print("Same-run future windows: PASS")
print("Uncertain negatives excluded: PASS")
print("Horizon consistency: PASS")
print("Features and targets separated: PASS")

print("\nPREDICTION LABEL GENERATION COMPLETED")
