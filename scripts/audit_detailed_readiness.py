from pathlib import Path
import pandas as pd

BASE = Path("data/processed/banking")
KEYS = ["run_id", "epoch", "service"]

TARGETS = [
    "critical_next_60s",
    "critical_next_180s",
    "critical_next_300s"
]

print("=== DETAILED ML READINESS AUDIT ===")

for split in ["train", "validation"]:

    print(f"\n{'=' * 60}")
    print(f"PARTITION: {split.upper()}")
    print("=" * 60)

    X = pd.read_parquet(
        BASE / f"features_{split}.parquet"
    )

    Y = pd.read_parquet(
        BASE / f"prediction_labels_{split}.parquet"
    )

    L = pd.read_parquet(
        BASE / f"labels_{split}.parquet"
    )

    # 1. Positive labels across independent runs

    data = X[KEYS].merge(
        Y[KEYS + TARGETS],
        on=KEYS,
        validate="one_to_one"
    )

    data["scenario"] = data["run_id"].str.split("_").str[0]

    print("\n--- POSITIVE RUN COVERAGE ---")

    for target in TARGETS:

        positives = data[data[target].eq(1)]

        print(f"\nTarget: {target}")
        print(
            "Runs with positive labels:",
            positives["run_id"].nunique()
        )

        print("\nPositive labels by scenario:")
        print(
            positives.groupby("scenario")
            .size().to_string()
        )

        print("\nPositive labels by service:")
        print(
            positives.groupby("service")
            .size().to_string()
        )

    # 2. Baseline reference candidates

    annotated = X.merge(
        L[KEYS + ["phase", "injection_active"]],
        on=KEYS,
        validate="one_to_one"
    )

    baseline = annotated[
        annotated["phase"].eq("baseline")
        & annotated["injection_active"].eq(0)
    ].copy()

    print("\n--- BASELINE REFERENCE QUALITY ---")

    coverage_col = "cpu_percent_60s_coverage"

    if coverage_col in baseline.columns:

        valid_history = baseline[
            baseline[coverage_col].ge(0.8)
        ].copy()

        print("Baseline candidates:", len(baseline))
        print(
            "Candidates with CPU history >= 80%:",
            len(valid_history)
        )

    else:
        raise KeyError(
            f"Expected coverage column not found: "
            f"{coverage_col}"
        )

    print("\nReference candidates per service:")

    print(
        valid_history.groupby("service").agg(
            observations=("run_id", "size"),
            independent_runs=("run_id", "nunique")
        ).to_string()
    )

    normal_scenario = valid_history[
        valid_history["run_id"].str.startswith("S01_")
    ]

    print("\nS01 normal scenario references:")

    print(
        normal_scenario.groupby("service")
        .size().to_string()
    )

    # 3. Inspect available critical-state fields

    states = pd.read_parquet(
        BASE / f"critical_states_{split}.parquet"
    )

    print("\n--- CRITICAL STATE SCHEMA ---")
    print(states.columns.tolist())

print("\nTest partition: NOT ACCESSED")
print("DETAILED READINESS AUDIT: COMPLETED")
