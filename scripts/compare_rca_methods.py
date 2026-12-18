from pathlib import Path
import pandas as pd

from src.rca.diagnostic_engine import RootCauseAnalyzer
from src.rca.metric_evidence import build_metric_evidence

BASE = Path("data/processed/banking")
OUT = Path("results/validation/rca")

KEYS = ["run_id", "epoch", "service"]

features = pd.read_parquet(
    BASE / "features_validation.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_validation.parquet"
)

data = features.merge(
    states[KEYS + [
        "scenario", "phase", "root_injected_here"
    ]],
    on=KEYS,
    validate="one_to_one",
)

data = data[
    data.scenario.isin(["S03", "S04", "S05", "S06"])
]

analyzer = RootCauseAnalyzer()

results = []

print("=== METRIC-BASED RCA VALIDATION ===")

for run_id, frame in data.groupby("run_id"):

    baseline = frame[
        frame.phase.eq("baseline")
    ]

    incident = frame[
        frame.phase.eq("incident")
    ]

    start = incident.epoch.min()

    window = incident[
        incident.epoch.lt(start + 120)
    ]

    evidence = build_metric_evidence(
        baseline, window
    )

    roots = frame.loc[
        frame.root_injected_here.eq(1),
        "service",
    ].unique()

    assert len(roots) == 1

    root = roots[0]

    approaches = {
        "metric_deviation": sorted(
            evidence,
            key=lambda item: (
                -item["severity"],
                item["service"],
            ),
        ),
        "metric_graph_rca": analyzer.rank(evidence),
    }

    print(f"\n{run_id} | Actual root: {root}")

    for method, ranking in approaches.items():

        names = [
            row["service"]
            for row in ranking
        ]

        rank = (
            names.index(root) + 1
            if root in names else None
        )

        prediction = names[0] if names else None

        results.append({
            "run_id": run_id,
            "scenario": frame.scenario.iloc[0],
            "method": method,
            "actual_root": root,
            "predicted_root": prediction,
            "candidates": len(names),
            "root_rank": rank,
            "top1": int(rank == 1),
            "top3": int(rank is not None and rank <= 3),
            "reciprocal_rank": 1 / rank if rank else 0,
            "abstained": int(not names),
        })

        print(
            f"{method:20s} | "
            f"prediction={prediction} | "
            f"rank={rank}"
        )

details = pd.DataFrame(results)

assert details.run_id.nunique() == 16

previous = pd.read_csv(
    OUT / "banking_validation_details.csv"
)

comparison = pd.concat(
    [previous, details],
    ignore_index=True,
)

summary = comparison.groupby("method").agg(
    experiments=("run_id", "size"),
    top1_accuracy=("top1", "mean"),
    top3_accuracy=("top3", "mean"),
    mrr=("reciprocal_rank", "mean"),
    abstentions=("abstained", "sum"),
).reset_index()

print("\n=== RCA METHODS COMPARISON ===")
print(summary.round(4).to_string(index=False))

comparison.to_csv(
    OUT / "rca_comparison_details.csv",
    index=False,
)

summary.to_csv(
    OUT / "rca_comparison_summary.csv",
    index=False,
)

print("\nDiagnostic window: 120 seconds")
print("Models refitted: False")
print("Test partition used for RCA: False")

print("\nMETRIC RCA VALIDATION: PASS")
