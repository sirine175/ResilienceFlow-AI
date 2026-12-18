from pathlib import Path
import pandas as pd

from src.rca.diagnostic_engine import RootCauseAnalyzer
from src.rca.score_evidence import build_evidence

BASE = Path("data/processed/banking")
OUT = Path("results/validation/rca")

OUT.mkdir(parents=True, exist_ok=True)

scores = pd.read_parquet(
    "results/validation/iforest/"
    "validation_anomaly_scores.parquet"
)

states = pd.read_parquet(
    BASE / "critical_states_validation.parquet"
)

scores = scores[
    scores.cohort.eq("strict")
    & scores.scenario.isin(["S03", "S04", "S05", "S06"])
    & scores.phase.eq("incident")
].copy()

analyzer = RootCauseAnalyzer()

results = []
rankings = []

print("=== BANKING RCA VALIDATION ===")

for run_id, frame in scores.groupby("run_id"):

    scenario = frame.scenario.iloc[0]
    start = frame.epoch.min()

    window = frame[
        frame.epoch.lt(start + 120)
    ]

    evidence = build_evidence(window)

    baseline = sorted(
        evidence,
        key=lambda row: (
            -row["severity"],
            row["service"],
        ),
    )

    proposed = analyzer.rank(evidence)

    # Ground truth is used only for evaluation.

    roots = states.loc[
        states.run_id.eq(run_id)
        & states.root_injected_here.eq(1),
        "service",
    ].unique()

    assert len(roots) == 1

    actual_root = roots[0]

    print(
        f"\n{run_id} | Actual root: {actual_root}"
    )

    for method, ranking in [
        ("severity_only", baseline),
        ("temporal_graph_rca", proposed),
    ]:

        names = [row["service"] for row in ranking]

        rank = (
            names.index(actual_root) + 1
            if actual_root in names else None
        )

        predicted_root = names[0] if names else None

        results.append({
            "run_id": run_id,
            "scenario": scenario,
            "method": method,
            "actual_root": actual_root,
            "predicted_root": predicted_root,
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
                "scenario": scenario,
                "method": method,
                "rank": position,
                **item,
            })

        print(
            f"{method:20s} | "
            f"prediction={predicted_root} | "
            f"rank={rank}"
        )

details = pd.DataFrame(results)

assert details.run_id.nunique() == 16
assert len(details) == 32

summary = details.groupby("method").agg(
    experiments=("run_id", "size"),
    top1_accuracy=("top1", "mean"),
    top3_accuracy=("top3", "mean"),
    mrr=("reciprocal_rank", "mean"),
    abstentions=("abstained", "sum"),
).reset_index()

print("\n=== RCA BENCHMARK SUMMARY ===")
print(summary.round(4).to_string(index=False))

print("\n=== RESULTS BY SCENARIO ===")

print(
    details.groupby(["method", "scenario"])[
        ["top1", "top3", "reciprocal_rank"]
    ].mean().round(4).to_string()
)

details.to_csv(
    OUT / "banking_validation_details.csv",
    index=False,
)

pd.DataFrame(rankings).to_csv(
    OUT / "banking_validation_rankings.csv",
    index=False,
)

summary.to_csv(
    OUT / "banking_validation_summary.csv",
    index=False,
)

print("\nDiagnostic window: 120 seconds")
print("Models refitted: False")
print("Test partition used for RCA: False")

print("\nBANKING RCA VALIDATION: PASS")
