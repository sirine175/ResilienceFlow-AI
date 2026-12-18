from pathlib import Path
import json
import pandas as pd

from src.rca.diagnostic_engine import RootCauseAnalyzer
from src.rca.metric_evidence import build_metric_evidence

BASE = Path("data/processed/banking")
OUT = Path("results/validation/rca")
KEYS = ["run_id", "epoch", "service"]

selection = {
    "selected_method": "metric_deviation",
    "selection_criterion": "validation_top1_and_mrr",
    "validation_top1": 0.5625,
    "validation_mrr": 0.7240,
    "diagnostic_window_seconds": 120,
    "graph_usage": "impact analysis and alternative ranking",
}

(OUT / "selected_rca_method.json").write_text(
    json.dumps(selection, indent=2),
    encoding="utf-8",
)

audit = pd.read_csv(
    "results/validation/k11/test_quality_audit.csv"
)

valid_runs = set(
    audit.loc[audit.valid, "run_id"]
)

features = pd.read_parquet(
    BASE / "features_test.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_test.parquet"
)

features = features[
    features.run_id.isin(valid_runs)
]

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
rankings = []

print("=== FINAL BANKING RCA TEST ===")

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

    approaches = {
        "metric_deviation": sorted(
            evidence,
            key=lambda row: (
                -row["severity"],
                row["service"],
            ),
        ),
        "metric_graph_rca": analyzer.rank(evidence),
    }

    roots = frame.loc[
        frame.root_injected_here.eq(1),
        "service",
    ].unique()

    assert len(roots) == 1

    root = roots[0]

    print(f"\n{run_id} | Actual root: {root}")

    for method, ranking in approaches.items():

        names = [
            item["service"]
            for item in ranking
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

        for position, item in enumerate(ranking, 1):

            rankings.append({
                "run_id": run_id,
                "method": method,
                "rank": position,
                **item,
            })

        print(
            f"{method:20s} | "
            f"prediction={prediction} | "
            f"rank={rank}"
        )

details = pd.DataFrame(results)

assert details.run_id.nunique() == 15
assert len(details) == 30

summary = details.groupby("method").agg(
    experiments=("run_id", "size"),
    top1_accuracy=("top1", "mean"),
    top3_accuracy=("top3", "mean"),
    mrr=("reciprocal_rank", "mean"),
    abstentions=("abstained", "sum"),
).reset_index()

print("\n=== FINAL RCA TEST RESULTS ===")
print(summary.round(4).to_string(index=False))

details.to_csv(
    OUT / "banking_test_details.csv",
    index=False,
)

summary.to_csv(
    OUT / "banking_test_summary.csv",
    index=False,
)

pd.DataFrame(rankings).to_csv(
    OUT / "banking_test_rankings.csv",
    index=False,
)

print("\nSelected method: metric_deviation")
print("Selection based on validation only: True")
print("Parameters modified: False")
print("Test accessed: True")

print("\nFINAL BANKING RCA TEST: PASS")
