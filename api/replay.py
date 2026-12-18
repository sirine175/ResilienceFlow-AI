from functools import lru_cache
from pathlib import Path
import json

import pandas as pd

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/replay", tags=["Replay"])

BASE = Path("data/processed/banking")
RESULTS = Path("results/validation/k11")

KEYS = ["run_id", "epoch", "service"]

METRICS = [
    "availability",
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "request_throughput",
    "error_rate_percent",
    "transaction_throughput",
]


@lru_cache(maxsize=1)
def load_replay_data():

    audit = pd.read_csv(
        RESULTS / "test_quality_audit.csv"
    )

    valid = set(
        audit.loc[audit.valid, "run_id"]
    )

    features = pd.read_parquet(
        BASE / "features_test.parquet"
    )

    labels = pd.read_parquet(
        BASE / "labels_test.parquet"
    )

    detection = pd.read_parquet(
        RESULTS / "final_detection_scores.parquet"
    )

    predictions = pd.read_parquet(
        RESULTS / "final_test_predictions.parquet"
    )

    features = features[
        features.run_id.isin(valid)
    ]

    data = features[KEYS + METRICS].merge(
        labels[KEYS + ["phase"]],
        on=KEYS,
        validate="one_to_one",
    )

    data = data.merge(
        detection[KEYS + [
            "anomaly_score",
            "anomaly_alert",
            "threshold",
        ]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    for horizon in [60, 180, 300]:

        subset = predictions[
            predictions.horizon_seconds.eq(horizon)
        ][KEYS + ["probability", "prediction"]]

        subset = subset.rename(
            columns={
                "probability": f"risk_{horizon}s",
                "prediction": f"alert_{horizon}s",
            }
        )

        data = data.merge(
            subset,
            on=KEYS,
            how="left",
            validate="one_to_one",
        )

    assert len(data) == 9654
    assert data.run_id.nunique() == 23

    return data.sort_values(KEYS)


@router.get("/runs")
def list_runs():

    data = load_replay_data()

    runs = []

    for run_id, frame in data.groupby("run_id"):

        runs.append({
            "run_id": run_id,
            "scenario": run_id.split("_")[0],
            "observations": len(frame),
            "time_points": int(frame.epoch.nunique()),
        })

    return {
        "mode": "recorded_test_replay",
        "runs": runs,
    }


@router.get("/runs/{run_id}")
def get_run(run_id: str):

    data = load_replay_data()

    frame = data[data.run_id.eq(run_id)]

    if frame.empty:
        raise HTTPException(
            status_code=404,
            detail="Replay experiment not found",
        )

    return {
        "mode": "recorded_test_replay",
        "run_id": run_id,
        "sampling_seconds": 10,
        "observations": json.loads(
            frame.to_json(orient="records")
        ),
    }
