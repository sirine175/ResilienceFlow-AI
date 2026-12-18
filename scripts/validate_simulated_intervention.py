from pathlib import Path
from datetime import datetime, timezone
import json
import time

import httpx
import pandas as pd

OUT = Path("results/validation/k16")

OUT.mkdir(parents=True, exist_ok=True)

BASE = "http://127.0.0.1:8003"
FAULT = BASE + "/simulation/fault"

records = []

with httpx.Client(timeout=20) as client:

    initial = client.get(FAULT).json()

    assert initial["mode"] == "normal", (
        "Account must be normal before the experiment"
    )

    def measure(phase, expected):

        for index in range(3):

            start = time.perf_counter()

            response = client.get(
                BASE + "/accounts/101"
            )

            duration = (
                time.perf_counter() - start
            ) * 1000

            records.append({
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "phase": phase,
                "status_code": response.status_code,
                "latency_ms": duration,
                "success": response.status_code == 200,
            })

            print(
                f"{phase:10s} | "
                f"HTTP {response.status_code} | "
                f"{duration:.2f} ms"
            )

            assert response.status_code == expected

            time.sleep(1)

        # Allow Prometheus to scrape the service.
        time.sleep(12)

        metrics = client.get(BASE + "/metrics")
        metrics.raise_for_status()

        (OUT / f"{phase}_metrics.txt").write_text(
            metrics.text,
            encoding="utf-8",
        )

        prometheus = client.get(
            "http://127.0.0.1:9090/api/v1/query",
            params={"query": "up"},
        )

        prometheus.raise_for_status()

        (OUT / f"{phase}_prometheus_up.json").write_text(
            json.dumps(prometheus.json(), indent=2),
            encoding="utf-8",
        )

    print("=== BASELINE ===")

    measure("baseline", 200)

    try:

        print("\n=== INJECTED INCIDENT ===")

        client.post(
            FAULT,
            json={
                "mode": "dependency_failure",
                "intensity": 1.0,
                "duration_seconds": 90,
            },
        ).raise_for_status()

        measure("incident", 503)

        print("\n=== DECISION SUPPORT ===")

        response = client.post(
            "http://127.0.0.1:8010/decision",
            json={
                "service": "account",
                "signal_type": "detected_anomaly",
                "dominant_metric": "error_rate_percent",
            },
        )

        response.raise_for_status()

        decision = response.json()

        print(json.dumps(decision, indent=2))

        (OUT / "decision.json").write_text(
            json.dumps(decision, indent=2),
            encoding="utf-8",
        )

    finally:

        print("\n=== CONTROLLED LAB INTERVENTION ===")

        result = client.delete(FAULT)

        result.raise_for_status()

        print(result.json())

    print("\n=== RECOVERY ===")

    measure("recovery", 200)

    assert client.get(FAULT).json()["mode"] == "normal"

data = pd.DataFrame(records)

data.to_csv(
    OUT / "intervention_measurements.csv",
    index=False,
)

summary = data.groupby("phase").agg(
    requests=("status_code", "size"),
    successful_requests=("success", "sum"),
    mean_latency_ms=("latency_ms", "mean"),
)

print("\n=== INTERVENTION SUMMARY ===")
print(summary.round(2).to_string())

summary.to_csv(
    OUT / "intervention_summary.csv"
)

print("\nSIMULATED INTERVENTION: PASS")
