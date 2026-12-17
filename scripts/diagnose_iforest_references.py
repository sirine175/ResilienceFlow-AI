from pathlib import Path
import pandas as pd

BASE = Path("data/processed/banking")

KEYS = ["run_id", "epoch", "service"]

THRESHOLDS = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

L = pd.read_parquet(
    BASE / "labels_train.parquet"
)

C = pd.read_parquet(
    BASE / "critical_states_train.parquet"
)

print("=== NORMAL REFERENCE DIAGNOSTIC ===")

data = X.merge(
    L[KEYS + ["phase", "injection_active"]],
    on=KEYS,
    validate="one_to_one"
)

data = data.merge(
    C[KEYS + THRESHOLDS + [
        "memory_reference_ready_epoch"
    ]],
    on=KEYS,
    validate="one_to_one"
)

assert len(data) == len(X)

data["scenario"] = (
    data["run_id"].str.split("_").str[0]
)

# 1. Inspect real phase names

print("\n--- ALL SCENARIOS AND PHASES ---")

print(
    data.groupby(
        ["scenario", "phase", "injection_active"],
        dropna=False
    ).size().to_string()
)

# 2. Inspect S01 independently

s01 = data[
    data["scenario"].eq("S01")
].copy()

s01["history_ok"] = (
    s01["cpu_percent_60s_coverage"]
    .ge(0.8)
    .fillna(False)
)

s01["available"] = (
    s01["availability"].eq(1)
    .fillna(False)
)

s01["core_metrics_ok"] = s01[
    [
        "cpu_percent",
        "memory_mb",
        "request_throughput"
    ]
].notna().all(axis=1)

print("\n--- S01 PHASE QUALITY ---")

print(
    s01.groupby(
        ["phase", "injection_active"],
        dropna=False
    ).agg(
        rows=("run_id", "size"),
        independent_runs=("run_id", "nunique"),
        history_ok=("history_ok", "sum"),
        available=("available", "sum"),
        core_metrics_ok=("core_metrics_ok", "sum")
    ).to_string()
)

# 3. Reproduce previous reference selection

normal_context = (
    data["phase"].eq("baseline")
    |
    (
        data["scenario"].eq("S01")
        & data["phase"].eq("incident")
    )
)

refs = data[
    normal_context
    & data["injection_active"].eq(0)
    & data["cpu_percent_60s_coverage"].ge(0.8)
    & data["availability"].eq(1)
    & data[
        [
            "cpu_percent",
            "memory_mb",
            "request_throughput"
        ]
    ].notna().all(axis=1)
].copy()

known_hit = (
    refs[THRESHOLDS]
    .eq(1)
    .fillna(False)
    .any(axis=1)
)

refs = refs[~known_hit].copy()

print("\n--- UNKNOWN CRITERIA DIAGNOSTIC ---")

print("Reference candidates:", len(refs))

for col in THRESHOLDS:

    unknown = int(refs[col].isna().sum())

    print(
        f"{col}: {unknown} unknown "
        f"({100 * unknown / max(len(refs), 1):.2f}%)"
    )

# 4. Unknown criteria by service

print("\n--- UNKNOWN CRITERIA BY SERVICE ---")

unknown_table = (
    refs[THRESHOLDS]
    .isna()
    .groupby(refs["service"])
    .sum()
)

print(unknown_table.to_string())

# 5. Inspect memory reference availability

print("\n--- MEMORY REFERENCE READINESS ---")

ready = refs[
    "memory_reference_ready_epoch"
]

print(
    "Missing memory reference timestamp:",
    int(ready.isna().sum())
)

print(
    "Before memory reference becomes available:",
    int(refs["epoch"].lt(ready).sum())
)

# 6. Inspect unknown error criterion

error_unknown = refs[
    refs["errors_threshold_hit"].isna()
]

print("\n--- UNKNOWN ERROR CRITERION ---")

print("Unknown error criteria:", len(error_unknown))

print(
    "Throughput below 0.5 req/s:",
    int(
        error_unknown["request_throughput"]
        .lt(0.5).sum()
    )
)

print(
    "Missing error rate:",
    int(
        error_unknown["error_rate_percent"]
        .isna().sum()
    )
)

print("\nTest partition: NOT ACCESSED")
print("Model trained: False")
print("REFERENCE DIAGNOSTIC: COMPLETED")
