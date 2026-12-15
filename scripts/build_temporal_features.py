import json
import math

from pathlib import Path
from banking_pipeline_config import SPLIT, report_name

import numpy as np
import pandas as pd


ROOT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

STEP = 10
WARMUP = 60
MIN_COVERAGE = 0.80
WINDOWS = [60, 180]

KEYS = [
    "run_id",
    "epoch",
    "service"
]

METRICS = [
    "availability",
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "request_throughput",
    "error_rate_percent",
    "transaction_throughput"
]

IDENTIFIERS = [
    "run_id",
    "epoch",
    "service",
    "timestamp",
    "experiment_id"
]

BASE_FEATURES = (
    METRICS
    + [f"{m}_missing" for m in METRICS]
    + ["transaction_applicable"]
)

FORBIDDEN = {
    "phase",
    "scenario",
    "injection_active",
    "root_injected_here",
    "root_cause",
    "history_within_run",
    "intensity",
    "fault_type",
    "split"
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def slope(values):

    valid = np.isfinite(values)

    if valid.sum() < 2:
        return np.nan

    x = np.arange(len(values))[valid] * STEP
    y = values[valid]

    x = x - x.mean()
    y = y - y.mean()

    denominator = np.dot(x, x)

    if denominator == 0:
        return np.nan

    return float(
        np.dot(x, y) / denominator
    )


def build_group(group):

    group = group.sort_values("epoch").copy()

    require(
        group["epoch"].diff().dropna().eq(STEP).all(),
        "Invalid temporal grid"
    )

    derived = {}

    for metric in METRICS:

        series = group[metric].astype(float)

        for seconds in WINDOWS:

            # Include both ends of the window.
            n = seconds // STEP + 1

            min_samples = math.ceil(
                MIN_COVERAGE * n
            )

            full_window = pd.Series(
                np.arange(len(group)) >= n - 1,
                index=group.index
            )

            rolling = series.rolling(
                window=n,
                min_periods=min_samples
            )

            prefix = f"{metric}_{seconds}s"

            coverage = (
                series.notna()
                .astype(float)
                .rolling(n, min_periods=n)
                .mean()
            )

            valid_window = (
                full_window
                & coverage.ge(MIN_COVERAGE)
            )

            derived[f"{prefix}_mean"] = (
                rolling.mean().where(valid_window)
            )

            derived[f"{prefix}_std"] = (
                rolling.std(ddof=0).where(valid_window)
            )

            derived[f"{prefix}_min"] = (
                rolling.min().where(valid_window)
            )

            derived[f"{prefix}_max"] = (
                rolling.max().where(valid_window)
            )

            derived[f"{prefix}_delta"] = (
                series.diff(n - 1).where(valid_window)
            )

            derived[f"{prefix}_slope"] = (
                rolling.apply(
                    slope,
                    raw=True
                ).where(valid_window)
            )

            derived[f"{prefix}_coverage"] = coverage

    return pd.concat(
        [
            group,
            pd.DataFrame(
                derived,
                index=group.index
            )
        ],
        axis=1
    )


print("\n=== TEMPORAL FEATURE ENGINEERING ===")

data = pd.read_parquet(
    ROOT / f"consolidated_{SPLIT}.parquet"
)

require(
    not data.duplicated(KEYS).any(),
    "Duplicate observations"
)

require(
    not FORBIDDEN.intersection(data.columns),
    "Forbidden label column detected"
)

require(
    set(IDENTIFIERS + BASE_FEATURES)
    .issubset(data.columns),
    "Missing required columns"
)

data = data[
    IDENTIFIERS + BASE_FEATURES
].copy()

input_rows = len(data)

data = data.sort_values(
    ["run_id", "service", "epoch"]
).reset_index(drop=True)

first_epoch = data.groupby(
    ["run_id", "service"]
)["epoch"].transform("min")

# Conservative warm-up exclusion.
data = data[
    data["epoch"] >= first_epoch + WARMUP
].copy()

warmup_removed = input_rows - len(data)

groups = []

causality_checks = 0

for (run_id, service), group in data.groupby(
    ["run_id", "service"],
    sort=False
):

    transformed = build_group(group)

    # Test whether future rows influence past features.

    if len(group) >= 20:

        cutoff = len(group) // 2

        prefix_only = build_group(
            group.iloc[:cutoff].copy()
        )

        pd.testing.assert_frame_equal(
            transformed.iloc[:cutoff],
            prefix_only
        )

        causality_checks += 1

    groups.append(transformed)


require(
    len(groups) > 0,
    "No observations after warm-up"
)

features = pd.concat(
    groups,
    ignore_index=True
)

features = features.sort_values(
    ["run_id", "service", "epoch"]
).reset_index(drop=True)

feature_columns = [
    c for c in features.columns
    if c not in IDENTIFIERS
]

require(
    not FORBIDDEN.intersection(feature_columns),
    "Data leakage detected"
)

require(
    not features.duplicated(KEYS).any(),
    "Duplicate feature rows"
)

require(
    not np.isinf(
        features[feature_columns].to_numpy(
            dtype=float
        )
    ).any(),
    "Infinite feature values"
)

expected_derived = (
    len(METRICS) * len(WINDOWS) * 7
)

require(
    len(feature_columns) ==
    len(BASE_FEATURES) + expected_derived,
    "Unexpected feature count"
)

print(f"Input observations: {input_rows}")
print(f"Warm-up rows removed: {warmup_removed}")
print(f"Output observations: {len(features)}")
print(f"Experiments: {features['run_id'].nunique()}")
print(f"Service/run groups: {len(groups)}")

print("\n=== FEATURE DIMENSIONS ===")

print(f"Identifier columns: {len(IDENTIFIERS)}")
print(f"Base features: {len(BASE_FEATURES)}")
print(f"Derived features: {expected_derived}")
print(f"Total model features: {len(feature_columns)}")
print(f"Total table columns: {len(features.columns)}")

print("\n=== FEATURE AVAILABILITY ===")

for seconds in WINDOWS:

    column = f"cpu_percent_{seconds}s_mean"

    available = int(
        features[column].notna().sum()
    )

    print(
        f"CPU {seconds}s window: "
        f"{available}/{len(features)}"
    )

missing_percent = {
    c: round(
        100 * features[c].isna().mean(),
        4
    )
    for c in feature_columns
}

manifest = {
    "sampling_seconds": STEP,
    "warmup_seconds": WARMUP,
    "windows_seconds": WINDOWS,
    "minimum_coverage": MIN_COVERAGE,
    "identifier_columns": IDENTIFIERS,
    "feature_columns": feature_columns,
    "forbidden_columns": sorted(FORBIDDEN),
    "normalization_applied": False,
    "imputation_applied": False
}

report = {
    "split": SPLIT,
    "input_rows": input_rows,
    "output_rows": len(features),
    "warmup_removed": warmup_removed,
    "experiments": int(
        features["run_id"].nunique()
    ),
    "service_run_groups": len(groups),
    "base_features": len(BASE_FEATURES),
    "derived_features": expected_derived,
    "total_features": len(feature_columns),
    "causality_checks": causality_checks,
    "missing_percent": missing_percent
}

destination = ROOT / f"features_{SPLIT}.parquet"
temporary = ROOT / f"features_{SPLIT}.parquet.tmp"

features.to_parquet(
    temporary,
    index=False,
    engine="pyarrow"
)

temporary.replace(destination)

(ROOT / report_name("feature_manifest.json")).write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

(REPORTS / report_name("feature_engineering_report.json")).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== SCIENTIFIC CHECKS ===")

print("Run/service isolation: PASS")
print("Temporal grid: PASS")
print("Forbidden features excluded: PASS")
print("Unique keys: PASS")
print("Finite numeric values: PASS")

print(
    f"Prefix causality tests: "
    f"{causality_checks}/{causality_checks} PASS"
)

print("\nTEMPORAL FEATURE ENGINEERING COMPLETED")
