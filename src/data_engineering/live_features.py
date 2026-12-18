from pathlib import Path
from datetime import datetime, timezone
import json
import math
import time

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SERVICES = [
    "auth", "customer", "account",
    "payment", "transfer", "notification",
]

METRICS = [
    "availability",
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "request_throughput",
    "error_rate_percent",
    "transaction_throughput",
]

KEYS = ["run_id", "epoch", "service"]

STEP = 10
WARMUP = 60
WINDOWS = [60, 180]
MIN_COVERAGE = 0.80


def collect_live(seconds=300):

    queries = json.loads(
        (ROOT / "monitoring" / "queries.json").read_text(
            encoding="utf-8-sig"
        )
    )

    assert set(queries) == set(METRICS)

    end = int(time.time() // STEP) * STEP - STEP

    start = end - seconds

    rows = {}

    for epoch in range(start, end + 1, STEP):

        for service in SERVICES:

            rows[(epoch, service)] = {
                "run_id": "live",
                "experiment_id": "live",
                "epoch": epoch,
                "timestamp": datetime.fromtimestamp(
                    epoch, timezone.utc
                ).isoformat(),
                "service": service,
                **{metric: np.nan for metric in METRICS},
            }

    with httpx.Client(
        timeout=30,
        trust_env=False,
    ) as client:

        for metric, query in queries.items():

            response = client.get(
                "http://127.0.0.1:9090/api/v1/query_range",
                params={
                    "query": query,
                    "start": start,
                    "end": end,
                    "step": STEP,
                },
            )

            response.raise_for_status()

            payload = response.json()

            if payload["status"] != "success":
                raise RuntimeError(payload)

            for series in payload["data"]["result"]:

                service = series["metric"].get(
                    "target_service"
                )

                if service not in SERVICES:
                    continue

                for epoch, value in series["values"]:

                    key = (int(epoch), service)
                    value = float(value)

                    if key not in rows:
                        continue

                    if not math.isfinite(value):
                        continue

                    if pd.notna(rows[key][metric]):
                        raise ValueError("Duplicate metric series")

                    rows[key][metric] = value

    return pd.DataFrame(rows.values())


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

    return float(np.dot(x, y) / denominator)


def build_group(group):

    group = group.sort_values("epoch").copy()

    assert group.epoch.diff().dropna().eq(STEP).all()

    derived = {}

    for metric in METRICS:

        series = group[metric].astype(float)

        for seconds in WINDOWS:

            n = seconds // STEP + 1

            minimum = math.ceil(
                MIN_COVERAGE * n
            )

            full_window = pd.Series(
                np.arange(len(group)) >= n - 1,
                index=group.index,
            )

            rolling = series.rolling(
                n, min_periods=minimum
            )

            prefix = f"{metric}_{seconds}s"

            coverage = (
                series.notna().astype(float)
                .rolling(n, min_periods=n)
                .mean()
            )

            valid = (
                full_window
                & coverage.ge(MIN_COVERAGE)
            )

            derived[f"{prefix}_mean"] = (
                rolling.mean().where(valid)
            )

            derived[f"{prefix}_std"] = (
                rolling.std(ddof=0).where(valid)
            )

            derived[f"{prefix}_min"] = (
                rolling.min().where(valid)
            )

            derived[f"{prefix}_max"] = (
                rolling.max().where(valid)
            )

            derived[f"{prefix}_delta"] = (
                series.diff(n - 1).where(valid)
            )

            derived[f"{prefix}_slope"] = (
                rolling.apply(slope, raw=True).where(valid)
            )

            derived[f"{prefix}_coverage"] = coverage

    return pd.concat([
        group,
        pd.DataFrame(derived, index=group.index),
    ], axis=1)


def prepare_features(data):

    identifiers = [
        "run_id", "epoch", "service",
        "timestamp", "experiment_id",
    ]

    data = data[identifiers + METRICS].copy()

    applicable = data.service.isin(
        ["payment", "transfer"]
    )

    data.loc[
        ~applicable, "transaction_throughput"
    ] = np.nan

    for metric in METRICS:

        data[metric + "_missing"] = (
            data[metric].isna().astype(int)
        )

    data["transaction_applicable"] = applicable.astype(int)

    first = data.groupby(
        ["run_id", "service"]
    ).epoch.transform("min")

    data = data[
        data.epoch.ge(first + WARMUP)
    ]

    groups = [
        build_group(group)
        for _, group in data.groupby(
            ["run_id", "service"]
        )
    ]

    return pd.concat(
        groups, ignore_index=True
    ).sort_values(KEYS).reset_index(drop=True)


if __name__ == "__main__":

    print("=== LIVE FEATURE ENGINEERING ===")

    raw = collect_live()

    features = prepare_features(raw)

    latest = features[
        features.epoch.eq(features.epoch.max())
    ]

    print("Raw observations:", len(raw))
    print("Latest observations:", len(latest))
    print("Model features:", len(features.columns) - 5)

    print(latest[[
        "service",
        "cpu_percent",
        "memory_mb",
        "latency_p95_ms",
        "cpu_percent_180s_mean",
    ]].to_string(index=False))

    assert len(latest) == 6
    assert len(features.columns) - 5 == 113

    print("\nLIVE FEATURE ENGINEERING: PASS")
