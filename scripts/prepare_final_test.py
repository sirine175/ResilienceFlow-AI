from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE = Path("data/processed/banking")
RAW = Path("data/raw/experiments")
OUT = Path("results/validation/k11")

OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit",
]

HORIZONS = [60, 180, 300]

inventory = pd.read_csv(
    BASE / "experiment_inventory.csv"
)

inventory = inventory[inventory.split == "test"]

assert len(inventory) == 24

audit = []

print("=== TEST DATA QUALITY AUDIT ===")

for row in inventory.itertuples():

    folder = RAW / row.run_id

    meta = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8-sig"
        )
    )

    quality = json.loads(
        (folder / "quality.json").read_text(
            encoding="utf-8-sig"
        )
    )

    reasons = []

    for phase in meta["phases"]:

        expected = phase["planned_duration"]

        actual = (
            phase["end_epoch"] - phase["start_epoch"]
        )

        tolerance = max(30, expected * 0.10)

        if abs(actual - expected) > tolerance:
            reasons.append(
                f"{phase['phase']}_duration_mismatch"
            )

    for metric in (
        "availability",
        "cpu_percent",
        "memory_mb",
    ):
        coverage = quality["coverage"][metric][
            "coverage_percent"
        ]

        if coverage < 90:
            reasons.append(f"low_coverage_{metric}")

    valid = len(reasons) == 0

    audit.append({
        "experiment_id": row.experiment_id,
        "run_id": row.run_id,
        "valid": valid,
        "reasons": "; ".join(reasons),
    })

    status = "PASS" if valid else "EXCLUDED"

    print(
        f"{row.experiment_id} | {status} | "
        f"{'; '.join(reasons)}"
    )

audit = pd.DataFrame(audit)

audit.to_csv(
    OUT / "test_quality_audit.csv",
    index=False,
)

valid_runs = set(
    audit.loc[audit.valid, "run_id"]
)

print("\nValid experiments:", len(valid_runs))
print("Excluded experiments:", 24 - len(valid_runs))

features = pd.read_parquet(
    BASE / "features_test.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_test.parquet"
)

features = features[
    features.run_id.isin(valid_runs)
].copy()

states = states[
    states.run_id.isin(valid_runs)
].copy()

data = features[KEYS].merge(
    states[KEYS + ["scenario", "phase"] + CRITERIA],
    on=KEYS,
    validate="one_to_one",
)

assert len(data) == len(features)

def build_labels(frame):

    frame = frame.sort_values("epoch").copy()

    epochs = frame.epoch.to_numpy()

    assert np.all(np.diff(epochs) == 10)

    values = frame[CRITERIA].to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    n = len(frame)

    current_safe = (values == 0).all(axis=1)

    frame["current_state_eligible"] = current_safe

    definite = (
        (values[:-2] == 1)
        & (values[1:-1] == 1)
        & (values[2:] == 1)
    ).any(axis=1)

    possible = (
        (values[:-2] != 0)
        & (values[1:-1] != 0)
        & (values[2:] != 0)
    ).any(axis=1)

    for horizon in HORIZONS:

        steps = horizon // 10

        target = np.full(n, np.nan)

        reason = np.full(
            n,
            "current_state_not_eligible",
            dtype=object,
        )

        for i in range(n):

            if not current_safe[i]:
                continue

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

        frame[f"critical_next_{horizon}s"] = target
        frame[f"label_reason_{horizon}s"] = reason

    return frame

result = pd.concat(
    [
        build_labels(group)
        for _, group in data.groupby(
            ["run_id", "service"],
            sort=False,
        )
    ],
    ignore_index=True,
)

columns = KEYS + [
    "scenario",
    "phase",
    "current_state_eligible",
]

for horizon in HORIZONS:
    columns += [
        f"critical_next_{horizon}s",
        f"label_reason_{horizon}s",
    ]

result = result[columns].sort_values(KEYS)

assert not result.duplicated(KEYS).any()
assert len(result) == len(features)

for shorter, longer in [(60, 180), (180, 300), (60, 300)]:

    inconsistent = (
        result[f"critical_next_{shorter}s"].eq(1)
        & result[f"critical_next_{longer}s"].eq(0)
    )

    assert not inconsistent.any()

result.to_parquet(
    BASE / "prediction_labels_operational_test.parquet",
    index=False,
)

print("\n=== OPERATIONAL TEST TARGETS ===")

for horizon in HORIZONS:

    y = result[f"critical_next_{horizon}s"]

    print(
        f"{horizon}s | "
        f"positive={y.eq(1).sum()} | "
        f"negative={y.eq(0).sum()} | "
        f"unknown={y.isna().sum()}"
    )

print("\n=== FINAL TEST PREPARATION ===")
print("Valid experiments:", len(valid_runs))
print("Observations:", len(result))
print("Train and validation preserved: True")
print("Models refitted: False")

print("\nTEST DATA PREPARATION: PASS")
