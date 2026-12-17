from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/prediction_readiness")

OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

HORIZONS = [60, 180, 300]
STEP_SECONDS = 10
CONFIRMATION_SAMPLES = 3

reports = []
group_reports = []
datasets = {}

summary = {
    "status": "pending",
    "protocol": "operational_prediction_v1",
    "sampling_seconds": STEP_SECONDS,
    "confirmation_samples": CONFIRMATION_SAMPLES,
    "horizons_seconds": HORIZONS,
    "all_scenarios_allowed": True,
    "cross_phase_prediction_allowed": True,
    "current_state_must_be_noncritical": True,
    "original_targets_preserved": True,
    "test_accessed": False,
    "model_trained": False,
    "partitions": {}
}

print("=== OPERATIONAL PREDICTION LABELS ===")


def build_labels(frame):

    frame = frame.sort_values("epoch").copy()

    epochs = frame["epoch"].to_numpy()

    assert np.all(
        np.diff(epochs) == STEP_SECONDS
    ), "Unexpected temporal gap"

    values = frame[CRITERIA].to_numpy(
        dtype=float,
        na_value=np.nan
    )

    n = len(frame)

    # Current observation must be known
    # and below every critical threshold.

    current_safe = (
        values == 0
    ).all(axis=1)

    frame["current_state_eligible"] = current_safe

    # A confirmed episode requires three
    # consecutive hits of the SAME criterion.

    definite = (
        (values[:-2] == 1)
        & (values[1:-1] == 1)
        & (values[2:] == 1)
    ).any(axis=1)

    # A missing criterion cannot be
    # automatically treated as negative.

    possible = (
        (values[:-2] != 0)
        & (values[1:-1] != 0)
        & (values[2:] != 0)
    ).any(axis=1)

    for horizon in HORIZONS:

        steps = horizon // STEP_SECONDS

        target = np.full(n, np.nan)

        reason = np.full(
            n,
            "current_state_not_eligible",
            dtype=object
        )

        for i in range(n):

            if not current_safe[i]:
                continue

            # Require the full future horizon
            # plus the two confirmation samples.

            if i + steps + 2 >= n:

                reason[i] = "incomplete_future"
                continue

            start = i + 1
            stop = i + steps + 1

            if definite[start:stop].any():

                target[i] = 1
                reason[i] = "confirmed_future_event"

            elif not possible[start:stop].any():

                target[i] = 0
                reason[i] = "no_possible_future_event"

            else:

                reason[i] = "uncertain_future_criteria"

        name = f"critical_next_{horizon}s"

        frame[name] = target

        frame[f"label_reason_{horizon}s"] = reason

    return frame


for split in ["train", "validation"]:

    print(f"\n{'='*60}")
    print(f"PARTITION: {split.upper()}")
    print("="*60)

    X = pd.read_parquet(
        BASE / f"features_{split}.parquet",
        columns=KEYS
    )

    states = pd.read_parquet(
        BASE / f"critical_states_{split}.parquet"
    )

    old = pd.read_parquet(
        BASE / f"prediction_labels_{split}.parquet"
    )

    expected_runs = (
        72 if split == "train" else 24
    )

    expected_rows = (
        27234 if split == "train" else 9072
    )

    assert len(X) == expected_rows
    assert X["run_id"].nunique() == expected_runs

    for table in [X, states, old]:
        assert not table.duplicated(KEYS).any()

    for col in CRITERIA:

        assert states[col].dropna().isin(
            [0, 1]
        ).all()

    data = X.merge(
        states[
            KEYS + [
                "scenario",
                "phase",
                "injection_active"
            ] + CRITERIA
        ],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert data["_merge"].eq("both").all()

    data = data.drop(columns="_merge")

    frames = []

    for _, frame in data.groupby(
        ["run_id", "service"],
        sort=False
    ):

        frames.append(build_labels(frame))

    result = pd.concat(
        frames,
        ignore_index=True
    ).sort_values(KEYS).reset_index(drop=True)

    assert len(result) == expected_rows
    assert not result.duplicated(KEYS).any()

    # Check identical observation keys.

    pd.testing.assert_frame_equal(
        result[KEYS],
        X[KEYS].sort_values(KEYS).reset_index(drop=True)
    )

    # Check consistency between horizons.

    for shorter, longer in [
        (60, 180),
        (180, 300),
        (60, 300)
    ]:

        inconsistent = (
            result[f"critical_next_{shorter}s"].eq(1)
            & result[f"critical_next_{longer}s"].eq(0)
        )

        assert not inconsistent.any()

    summary["partitions"][split] = {
        "rows": len(result),
        "experiments": expected_runs,
        "current_state_eligible": int(
            result["current_state_eligible"].sum()
        )
    }

    print("Rows:", len(result))

    print(
        "Eligible current states:",
        int(result["current_state_eligible"].sum())
    )

    for horizon in HORIZONS:

        target = f"critical_next_{horizon}s"

        print(f"\n--- HORIZON {horizon}s ---")

        for version, table in [
            ("conditional", old),
            ("operational", result)
        ]:

            y = table[target]

            positive = int(y.eq(1).sum())
            negative = int(y.eq(0).sum())
            unknown = int(y.isna().sum())

            assert positive + negative + unknown == len(y)

            usable = positive + negative

            positive_rate = (
                100 * positive / usable
                if usable else np.nan
            )

            positive_runs = int(
                table.loc[
                    y.eq(1).fillna(False),
                    "run_id"
                ].nunique()
            )

            reports.append({
                "partition": split,
                "version": version,
                "horizon_seconds": horizon,
                "positive": positive,
                "negative": negative,
                "unknown": unknown,
                "usable": usable,
                "positive_percent": positive_rate,
                "positive_runs": positive_runs
            })

            print(
                f"{version:12s} | "
                f"positive={positive:5d} | "
                f"negative={negative:5d} | "
                f"unknown={unknown:5d} | "
                f"usable={usable:5d} | "
                f"positive_runs={positive_runs}"
            )

        print("\nOperational labels by scenario:")

        scenario_table = result.groupby(
            "scenario"
        )[target].agg(
            positive=lambda s: int(s.eq(1).sum()),
            negative=lambda s: int(s.eq(0).sum()),
            unknown=lambda s: int(s.isna().sum())
        )

        print(scenario_table.to_string())

        print("\nOperational label reasons:")

        print(
            result[f"label_reason_{horizon}s"]
            .value_counts().to_string()
        )

        for dimension in [
            "scenario", "phase", "service"
        ]:

            for group, table in result.groupby(dimension):

                y = table[target]

                group_reports.append({
                    "partition": split,
                    "horizon_seconds": horizon,
                    "dimension": dimension,
                    "group": group,
                    "positive": int(y.eq(1).sum()),
                    "negative": int(y.eq(0).sum()),
                    "unknown": int(y.isna().sum())
                })

    columns = KEYS + [
        "scenario",
        "phase",
        "current_state_eligible"
    ]

    for horizon in HORIZONS:

        columns.extend([
            f"critical_next_{horizon}s",
            f"label_reason_{horizon}s"
        ])

    datasets[split] = result[columns].copy()

# Validate partition isolation.

assert not (
    set(datasets["train"]["run_id"])
    & set(datasets["validation"]["run_id"])
)

# Export new datasets without overwriting
# the conditional prediction targets.

for split, table in datasets.items():

    table.to_parquet(
        BASE / f"prediction_labels_operational_{split}.parquet",
        index=False
    )

report = pd.DataFrame(reports)

report.to_csv(
    OUT / "prediction_protocol_comparison.csv",
    index=False
)

pd.DataFrame(group_reports).to_csv(
    OUT / "operational_target_distribution.csv",
    index=False
)

summary["status"] = "passed"
summary["partition_isolation"] = True

with open(
    OUT / "operational_label_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL PROTOCOL COMPARISON ===")

print(report.round(3).to_string(index=False))

print("\nOriginal targets preserved: True")
print("Partition isolation: True")
print("Test accessed: False")
print("Model trained: False")

print("\nOPERATIONAL PREDICTION LABELS: PASS")
