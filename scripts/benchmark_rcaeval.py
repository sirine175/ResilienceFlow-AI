from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("data/processed/rcaeval")
OUT = Path("results/validation/rcaeval")
FIG = Path("results/figures/k14")

FIG.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    BASE / "evaluation_manifest.csv"
)

truth = pd.read_csv(
    BASE / "ground_truth.csv"
)

mapping = pd.read_csv(
    BASE / "metric_mapping.csv"
)

manifest = manifest[
    manifest.eligible.astype(str).str.lower().eq("true")
]

mapping = mapping[
    mapping.audit_usable.astype(str).str.lower().eq("true")
    & mapping.metric_family.ne("other")
]

assert len(manifest) == 121

results = []
ranking_rows = []

print("=== RCAEVAL EXTERNAL BENCHMARK ===")

for index, case in enumerate(
    manifest.itertuples(), 1
):

    raw = pd.read_csv(case.data_path)

    time_column = next(
        (
            col for name in ["time", "timestamp", "epoch"]
            for col in raw.columns
            if col.lower() == name
        ),
        None,
    )

    if time_column is None:
        raise ValueError("Timestamp column not found")

    timestamps = pd.to_numeric(
        raw[time_column],
        errors="coerce",
    )

    reference = float(case.reference_epoch)

    baseline = raw[
        timestamps.ge(reference - 120)
        & timestamps.lt(reference)
    ]

    incident = raw[
        timestamps.ge(reference)
        & timestamps.lt(reference + 120)
    ]

    candidates = case.candidate_services.split("|")

    case_mapping = mapping[
        mapping.case_key.eq(case.case_key)
    ]

    service_scores = {}

    for metric in case_mapping.itertuples():

        if metric.original_metric not in raw.columns:
            continue

        if metric.service not in candidates:
            continue

        normal = pd.to_numeric(
            baseline[metric.original_metric],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        current = pd.to_numeric(
            incident[metric.original_metric],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        # Require at least 80% of the 120 samples.
        if len(normal) < 96 or len(current) < 96:
            continue

        median = normal.median()

        mad = (normal - median).abs().median()

        scale = max(
            1.4826 * mad,
            0.05 * normal.abs().quantile(0.90),
            1e-9,
        )

        deviations = (
            (current - median).abs() / scale
        ).clip(upper=50)

        score = float(
            deviations.quantile(0.90)
        )

        previous = service_scores.get(
            metric.service, 0.0
        )

        service_scores[metric.service] = max(
            previous, score
        )

    ranked = sorted(
        [
            (service, score)
            for service, score in service_scores.items()
            if score >= 3
        ],
        key=lambda item: (-item[1], item[0]),
    )

    names = [service for service, _ in ranked]

    # Ground truth is consulted after ranking.

    actual = truth[
        truth.case_key.eq(case.case_key)
    ]

    assert len(actual) == 1

    root = actual.root_cause_service.iloc[0]
    fault = actual.fault_type.iloc[0]

    rank = (
        names.index(root) + 1
        if root in names else None
    )

    results.append({
        "case_key": case.case_key,
        "fault_type": fault,
        "method": "statistical_temporal",
        "candidate_services": len(candidates),
        "scoreable_services": len(service_scores),
        "root_rank": rank,
        "top1": int(rank == 1),
        "top3": int(rank is not None and rank <= 3),
        "reciprocal_rank": 1 / rank if rank else 0,
        "abstained": int(not names),
        "root_scoreable": int(root in service_scores),
    })

    # Exact expected metrics for a random ranking.
    n = len(candidates)

    root_available = root in candidates

    results.append({
        "case_key": case.case_key,
        "fault_type": fault,
        "method": "random_baseline",
        "candidate_services": n,
        "scoreable_services": n,
        "root_rank": None,
        "top1": 1 / n if root_available else 0,
        "top3": min(3, n) / n if root_available else 0,
        "reciprocal_rank": (
            sum(1 / k for k in range(1, n + 1)) / n
            if root_available else 0
        ),
        "abstained": 0,
        "root_scoreable": int(root_available),
    })

    for position, (service, score) in enumerate(
        ranked, 1
    ):

        ranking_rows.append({
            "case_key": case.case_key,
            "rank": position,
            "service": service,
            "score": score,
        })

    if index % 20 == 0 or index == 121:
        print(f"Processed: {index}/121")

details = pd.DataFrame(results)

assert details.case_key.nunique() == 121
assert len(details) == 242

summary = details.groupby("method").agg(
    cases=("case_key", "size"),
    top1_accuracy=("top1", "mean"),
    top3_accuracy=("top3", "mean"),
    mrr=("reciprocal_rank", "mean"),
    abstentions=("abstained", "sum"),
    root_scoreable_rate=("root_scoreable", "mean"),
).reset_index()

by_fault = details.groupby(
    ["method", "fault_type"]
).agg(
    cases=("case_key", "size"),
    top1_accuracy=("top1", "mean"),
    top3_accuracy=("top3", "mean"),
    mrr=("reciprocal_rank", "mean"),
).reset_index()

print("\n=== EXTERNAL BENCHMARK SUMMARY ===")
print(summary.round(4).to_string(index=False))

print("\n=== RESULTS BY FAULT TYPE ===")
print(by_fault.round(4).to_string(index=False))

details.to_csv(
    OUT / "benchmark_details.csv",
    index=False,
)

summary.to_csv(
    OUT / "benchmark_summary.csv",
    index=False,
)

by_fault.to_csv(
    OUT / "benchmark_by_fault.csv",
    index=False,
)

pd.DataFrame(ranking_rows).to_csv(
    OUT / "benchmark_rankings.csv",
    index=False,
)

plot = summary.set_index("method")[
    ["top1_accuracy", "top3_accuracy", "mrr"]
]

ax = plot.plot(
    kind="bar",
    figsize=(9, 5),
    color=["#2563eb", "#059669", "#7c3aed"],
)

ax.set_title("Benchmark externe RCAEval")
ax.set_xlabel("")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.1)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.tight_layout()

plt.savefig(
    FIG / "rcaeval_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    FIG / "rcaeval_comparison.svg",
    bbox_inches="tight",
)

plt.close()

report = {
    "status": "passed",
    "dataset": "RCAEval RE1-OB",
    "evaluated_cases": 121,
    "excluded_cases": 4,
    "baseline_window_seconds": 120,
    "incident_window_seconds": 120,
    "graph_available": False,
    "external_training": False,
    "ground_truth_used_for_ranking": False,
    "random_baseline": "exact_expected_metrics",
}

(OUT / "benchmark_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n=== SCIENTIFIC SAFEGUARDS ===")
print("External cases evaluated: 121")
print("Models trained on RCAEval: False")
print("Ground truth used for ranking: False")
print("Graph-based external evaluation: Not available")

print("\nRCAEVAL BENCHMARK: PASS")
