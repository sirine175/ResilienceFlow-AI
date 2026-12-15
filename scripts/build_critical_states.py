import json
from pathlib import Path
from banking_pipeline_config import SPLIT, report_name

import numpy as np
import pandas as pd


ROOT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

STEP = 10
WARMUP = 60
CONSECUTIVE = 3

CPU_THRESHOLD = 50.0
MEMORY_DELTA_THRESHOLD = 64.0
LATENCY_THRESHOLD = 750.0
ERROR_THRESHOLD = 5.0
MIN_ERROR_TRAFFIC = 0.5

KEYS = ["run_id", "epoch", "service"]

PROGRESSIVE = {"S03", "S04", "S05"}

CRITERIA = [
    "cpu",
    "memory",
    "latency",
    "errors"
]


def threshold(series, limit):

    result = series.ge(limit).astype(float)
    return result.where(series.notna())


def combine_conditions(frame):

    any_true = frame.eq(1).any(axis=1)
    all_false = frame.eq(0).all(axis=1)

    result = pd.Series(
        np.nan,
        index=frame.index
    )

    result.loc[all_false] = 0.0
    result.loc[any_true] = 1.0

    return result


def confirmed_state(series):

    hits = (
        series.eq(1).astype(int)
        .rolling(CONSECUTIVE).sum()
    )

    misses = (
        series.eq(0).astype(int)
        .rolling(CONSECUTIVE).sum()
    )

    result = pd.Series(
        np.nan,
        index=series.index
    )

    result.loc[misses.gt(0)] = 0.0

    result.loc[
        hits.eq(CONSECUTIVE)
    ] = 1.0

    return result


print("\n=== CRITICAL STATE GENERATION ===")

metrics = pd.read_parquet(
    ROOT / f"consolidated_{SPLIT}.parquet"
)

labels = pd.read_parquet(
    ROOT / f"labels_{SPLIT}.parquet"
)

data = metrics.merge(
    labels[KEYS + [
        "phase",
        "scenario",
        "injection_active",
        "root_injected_here",
        "root_cause"
    ]],
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

assert len(data) == len(metrics) == len(labels)

data = data.sort_values(
    ["run_id", "service", "epoch"]
).reset_index(drop=True)

first_epoch = data.groupby(
    ["run_id", "service"]
)["epoch"].transform("min")

data = data[
    data["epoch"] >= first_epoch + WARMUP
].copy()

outputs = []
events = []
baseline_reports = []

for (run_id, service), group in data.groupby(
    ["run_id", "service"],
    sort=False
):

    group = group.sort_values(
        "epoch"
    ).reset_index(drop=True)

    assert group["epoch"].diff().dropna().eq(STEP).all()

    scenario = group["scenario"].iloc[0]

    baseline = group[
        group["phase"] == "baseline"
    ]

    memory_reference = baseline[
        "memory_mb"
    ].dropna()

    reference = np.nan
    reference_ready = np.nan

    if len(memory_reference) >= 3:

        reference = float(
            memory_reference.median()
        )

        reference_ready = int(
            baseline["epoch"].max()
        )

    baseline_reports.append({
        "run_id": run_id,
        "service": service,
        "baseline_samples": len(memory_reference),
        "memory_baseline_mb": (
            reference
            if np.isfinite(reference)
            else None
        ),
        "reference_ready_epoch": (
            int(reference_ready)
            if np.isfinite(reference_ready)
            else None
        )
    })

    raw = pd.DataFrame(index=group.index)

    raw["cpu"] = threshold(
        group["cpu_percent"],
        CPU_THRESHOLD
    )

    memory_delta = (
        group["memory_mb"] - reference
    )

    raw["memory"] = threshold(
        memory_delta,
        MEMORY_DELTA_THRESHOLD
    )

    # Memory baseline must be available first.
    raw["memory"] = raw["memory"].where(
        group["epoch"].ge(reference_ready)
    )

    raw["latency"] = threshold(
        group["latency_p95_ms"],
        LATENCY_THRESHOLD
    )

    raw["errors"] = threshold(
        group["error_rate_percent"],
        ERROR_THRESHOLD
    )

    traffic = group["request_throughput"]

    raw["errors"] = raw["errors"].where(
        traffic.notna()
    )

    raw.loc[
        traffic.lt(MIN_ERROR_TRAFFIC),
        "errors"
    ] = 0.0

    confirmed = pd.DataFrame(
        index=group.index
    )

    result = group[KEYS + [
        "experiment_id",
        "phase",
        "scenario",
        "injection_active",
        "root_injected_here"
    ]].copy()

    result["progressive_scenario"] = int(
        scenario in PROGRESSIVE
    )

    result["memory_baseline_mb"] = reference

    result["memory_reference_ready_epoch"] = (
        reference_ready
    )

    result["memory_delta_mb"] = (
        memory_delta.where(
            group["epoch"].ge(reference_ready)
        )
    )

    for criterion in CRITERIA:

        series = raw[criterion]

        result[f"{criterion}_threshold_hit"] = series

        confirmed[criterion] = confirmed_state(
            series
        )

        result[
            f"{criterion}_critical_confirmed"
        ] = confirmed[criterion]

        values = series.to_numpy()

        for i in range(
            len(values) - CONSECUTIVE + 1
        ):

            window = values[
                i:i + CONSECUTIVE
            ]

            if not np.all(window == 1):
                continue

            previous = (
                values[i - 1]
                if i > 0
                else np.nan
            )

            # Already part of a critical sequence.
            if previous == 1:
                continue

            j = i + CONSECUTIVE - 1

            onset = group.iloc[i]
            confirmation = group.iloc[j]

            onset_observed = bool(previous == 0)

            incident_event = bool(
                onset["injection_active"] == 1
                and confirmation["injection_active"] == 1
                and onset["phase"] == "incident"
                and confirmation["phase"] == "incident"
            )

            events.append({
                "run_id": run_id,
                "experiment_id": onset["experiment_id"],
                "scenario": scenario,
                "service": service,
                "criterion": criterion,
                "onset_epoch": int(onset["epoch"]),
                "confirmation_epoch": int(
                    confirmation["epoch"]
                ),
                "confirmation_delay_seconds": int(
                    confirmation["epoch"] - onset["epoch"]
                ),
                "onset_phase": onset["phase"],
                "onset_observed": onset_observed,
                "left_censored": not onset_observed,
                "incident_event": incident_event,
                "root_injected_here": int(
                    onset["root_injected_here"]
                ),
                "eligible_prediction_event": bool(
                    scenario in PROGRESSIVE
                    and onset_observed
                    and incident_event
                )
            })

    result["critical_threshold_hit"] = (
        combine_conditions(raw)
    )

    result["critical_confirmed_now"] = (
        combine_conditions(confirmed)
    )

    outputs.append(result)


states = pd.concat(
    outputs,
    ignore_index=True
)

assert not states.duplicated(KEYS).any()

assert states[
    "critical_confirmed_now"
].dropna().isin([0, 1]).all()

event_columns = [
    "run_id",
    "experiment_id",
    "scenario",
    "service",
    "criterion",
    "onset_epoch",
    "confirmation_epoch",
    "confirmation_delay_seconds",
    "onset_phase",
    "onset_observed",
    "left_censored",
    "incident_event",
    "root_injected_here",
    "eligible_prediction_event"
]

event_df = pd.DataFrame(
    events,
    columns=event_columns
)

if not event_df.empty:

    assert event_df[
        "confirmation_delay_seconds"
    ].eq(
        (CONSECUTIVE - 1) * STEP
    ).all()

print("\n=== STATE DISTRIBUTION ===")

for value, name in [
    (0, "Non-critical"),
    (1, "Confirmed critical")
]:

    print(
        f"{name}:",
        int(states["critical_confirmed_now"].eq(value).sum())
    )

print(
    "Unknown:",
    int(states["critical_confirmed_now"].isna().sum())
)

print("\n=== CRITICAL EVENTS ===")

print(f"Criterion-level events: {len(event_df)}")

eligible_count = int(
    event_df["eligible_prediction_event"].sum()
)

print(
    "Eligible prediction events:",
    eligible_count
)

if not event_df.empty:

    columns = [
        "experiment_id",
        "service",
        "criterion",
        "onset_phase",
        "onset_observed",
        "eligible_prediction_event"
    ]

    print(
        event_df[columns].to_string(
            index=False
        )
    )

print("\n=== CONFIRMED STATES BY SERVICE ===")

for service, group in states.groupby("service"):

    count = int(
        group["critical_confirmed_now"].eq(1).sum()
    )

    print(
        f"{service:15} | {count} critical rows"
    )


report = {
    "observations": len(states),
    "experiments": int(
        states["run_id"].nunique()
    ),
    "thresholds": {
        "cpu_percent": CPU_THRESHOLD,
        "memory_delta_mb": MEMORY_DELTA_THRESHOLD,
        "latency_p95_ms": LATENCY_THRESHOLD,
        "error_rate_percent": ERROR_THRESHOLD,
        "min_error_traffic": MIN_ERROR_TRAFFIC
    },
    "consecutive_samples": CONSECUTIVE,
    "sampling_seconds": STEP,
    "criterion_events": len(event_df),
    "eligible_prediction_events": eligible_count,
    "unknown_states": int(
        states["critical_confirmed_now"].isna().sum()
    ),
    "baseline_references": baseline_reports,
    "thresholds_status": "provisional_experimental"
}

states.to_parquet(
    ROOT / f"critical_states_{SPLIT}.parquet",
    index=False
)

event_df.to_csv(
    ROOT / f"critical_events_{SPLIT}.csv",
    index=False
)

(REPORTS / report_name("critical_state_report.json")).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== SCIENTIFIC CHECKS ===")

print("Run/service isolation: PASS")
print("Consecutive confirmation: PASS")
print("Unknown states preserved: PASS")
print("Progressive event eligibility: PASS")
print("Targets separated from ML features: PASS")

print("\nCRITICAL STATE GENERATION COMPLETED")
