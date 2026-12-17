from pathlib import Path
import json
import pandas as pd

BASE = Path("data/processed/banking")
OUT = Path("results/validation/ml_readiness")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

SERVICES = {
    "account", "auth", "customer",
    "notification", "payment", "transfer"
}

THRESHOLDS = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

print("=== ISOLATION FOREST REFERENCE PREPARATION V2 ===")

# 1. Load Train only

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

L = pd.read_parquet(
    BASE / "labels_train.parquet"
)

C = pd.read_parquet(
    BASE / "critical_states_train.parquet"
)

for frame in [X, L, C]:
    assert not frame.duplicated(KEYS).any()

data = X.merge(
    L[KEYS + ["phase", "injection_active"]],
    on=KEYS,
    validate="one_to_one"
)

assert len(data) == len(X)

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

assert set(data["service"]) == SERVICES
assert data["run_id"].nunique() == 72

# 2. Select normal experimental contexts

normal_context = (
    data["phase"].eq("baseline")
    |
    (
        data["scenario"].eq("S01")
        & data["phase"].eq("observation")
    )
)

candidates = data[
    normal_context
    & data["injection_active"].eq(0)
].copy()

print("\n--- NORMAL CONTEXT SELECTION ---")
print("Initial candidates:", len(candidates))

print(
    candidates.groupby(["scenario", "phase"])
    .size().to_string()
)

# 3. Metric quality

core_metrics = [
    "cpu_percent",
    "memory_mb",
    "request_throughput"
]

quality_mask = (
    candidates["cpu_percent_60s_coverage"].ge(0.8)
    & candidates["availability"].eq(1)
    & candidates[core_metrics].notna().all(axis=1)
)

quality_refs = candidates[
    quality_mask.fillna(False)
].copy()

print("\n--- QUALITY FILTER ---")
print("Before:", len(candidates))
print("After:", len(quality_refs))

# 4. Remove known threshold violations

known_hit = (
    quality_refs[THRESHOLDS]
    .eq(1)
    .fillna(False)
    .any(axis=1)
)

refs = quality_refs[~known_hit].copy()

print("\n--- THRESHOLD FILTER ---")
print("Known hits excluded:", int(known_hit.sum()))

# 5. Verify unknown criteria

other_criteria = [
    "cpu_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

unknown_other = (
    refs[other_criteria].isna().any(axis=1)
)

memory_unknown = refs[
    "memory_threshold_hit"
].isna()

memory_reference_not_ready = (
    refs["memory_reference_ready_epoch"].notna()
    & refs["epoch"].lt(
        refs["memory_reference_ready_epoch"]
    )
)

unexplained_memory_unknown = (
    memory_unknown
    & ~memory_reference_not_ready
)

invalid_unknown = (
    unknown_other
    | unexplained_memory_unknown
)

print("\n--- UNKNOWN CRITERIA CONTROL ---")
print("Unknown non-memory criteria:", int(unknown_other.sum()))
print("Unknown memory criteria:", int(memory_unknown.sum()))
print(
    "Unexplained memory unknown:",
    int(unexplained_memory_unknown.sum())
)
print(
    "Invalid unknown references excluded:",
    int(invalid_unknown.sum())
)

refs = refs[~invalid_unknown].copy()

# 6. Strict sensitivity cohort

strict_mask = (
    refs[THRESHOLDS]
    .eq(0)
    .fillna(False)
    .all(axis=1)
)

strict_refs = refs[strict_mask].copy()

s01 = refs[
    refs["scenario"].eq("S01")
].copy()

print("\n--- FINAL REFERENCE COHORTS ---")
print("Main reference candidates:", len(refs))
print("Strict reference candidates:", len(strict_refs))
print("S01 reference candidates:", len(s01))

# 7. Reference diversity

service_report = refs.groupby("service").agg(
    observations=("run_id", "size"),
    independent_runs=("run_id", "nunique")
)

scenario_report = refs.groupby(
    ["scenario", "service"]
).size().unstack(fill_value=0)

print("\n--- MAIN REFERENCES BY SERVICE ---")
print(service_report.to_string())

print("\n--- REFERENCES BY SCENARIO ---")
print(scenario_report.to_string())

print("\n--- S01 NORMAL REFERENCES ---")
print(
    s01.groupby("service").agg(
        observations=("run_id", "size"),
        independent_runs=("run_id", "nunique")
    ).to_string()
)

print("\n--- STRICT REFERENCES BY SERVICE ---")
print(
    strict_refs.groupby("service").agg(
        observations=("run_id", "size"),
        independent_runs=("run_id", "nunique")
    ).to_string()
)

# 8. Validate BEFORE exporting

assert len(refs) > 0
assert set(refs["service"]) == SERVICES
assert set(s01["service"]) == SERVICES

assert not refs.duplicated(KEYS).any()
assert refs["injection_active"].eq(0).all()

assert not (
    refs[THRESHOLDS]
    .eq(1)
    .fillna(False)
    .any(axis=1)
).any()

assert not refs[other_criteria].isna().any().any()

remaining_unknown = refs[
    "memory_threshold_hit"
].isna()

assert refs.loc[
    remaining_unknown,
    "memory_reference_ready_epoch"
].notna().all()

assert refs.loc[
    remaining_unknown, "epoch"
].lt(
    refs.loc[
        remaining_unknown,
        "memory_reference_ready_epoch"
    ]
).all()

# 9. Export validated reference keys

export_columns = KEYS + ["scenario", "phase"]

refs[export_columns].to_parquet(
    OUT / "iforest_train_reference_keys.parquet",
    index=False
)

strict_refs[export_columns].to_parquet(
    OUT / "iforest_train_strict_reference_keys.parquet",
    index=False
)

service_report.to_csv(
    OUT / "iforest_reference_by_service.csv"
)

scenario_report.to_csv(
    OUT / "iforest_reference_by_scenario.csv"
)

summary = {
    "status": "passed",
    "partition": "train",
    "initial_candidates": int(len(candidates)),
    "quality_candidates": int(len(quality_refs)),
    "excluded_known_critical_hits": int(known_hit.sum()),
    "excluded_invalid_unknown": int(invalid_unknown.sum()),
    "final_candidates": int(len(refs)),
    "strict_candidates": int(len(strict_refs)),
    "s01_candidates": int(len(s01)),
    "independent_runs": int(refs["run_id"].nunique()),
    "s01_independent_runs": int(s01["run_id"].nunique()),
    "explained_memory_unknown": int(remaining_unknown.sum()),
    "services_covered": True,
    "s01_all_services_covered": True,
    "validation_accessed": False,
    "test_accessed": False,
    "model_trained": False
}

with open(
    OUT / "iforest_reference_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL REFERENCE SUMMARY ===")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nISOLATION FOREST REFERENCE PREPARATION: PASS")
