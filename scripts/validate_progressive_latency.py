import csv
import time
import statistics

from pathlib import Path
from datetime import datetime, timezone

import httpx


BASE = "http://127.0.0.1"
FAULT_URL = f"{BASE}:8003/simulation/fault"

PAYMENT = {
    "customer_id": 1,
    "account_id": 101,
    "amount_cents": 1
}

results = []


with httpx.Client(timeout=20) as client:

    def measure(phase, elapsed):

        requests = [
            ("account", "GET",
             f"{BASE}:8003/accounts/101", None),

            ("payment", "POST",
             f"{BASE}:8004/payments", PAYMENT)
        ]

        for service, method, url, payload in requests:

            start = time.perf_counter()

            response = client.request(
                method, url, json=payload
            )

            latency = (
                time.perf_counter() - start
            ) * 1000

            results.append({
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "scenario": "S03",
                "phase": phase,
                "elapsed_seconds": elapsed,
                "service": service,
                "latency_ms": round(latency, 3),
                "status_code": response.status_code
            })

            print(
                f"{phase:10} | "
                f"{elapsed:3.0f}s | "
                f"{service:10} | "
                f"{latency:8.2f} ms | "
                f"HTTP {response.status_code}"
            )

            response.raise_for_status()

    try:

        client.delete(FAULT_URL).raise_for_status()

        print("\n=== BASELINE ===")

        for i in range(5):
            measure("baseline", i)
            time.sleep(1)

        print("\n=== PROGRESSIVE LATENCY ===")

        response = client.post(
            FAULT_URL,
            json={
                "mode": "latency",
                "intensity": 1.0,
                "duration_seconds": 90
            }
        )

        response.raise_for_status()

        started = time.monotonic()

        for target in range(0, 76, 15):

            remaining = (
                target -
                (time.monotonic() - started)
            )

            if remaining > 0:
                time.sleep(remaining)

            elapsed = time.monotonic() - started

            measure("incident", elapsed)

    finally:

        print("\n=== RESET ===")

        client.delete(FAULT_URL).raise_for_status()

    print("\n=== RECOVERY ===")

    for i in range(3):
        measure("recovery", i)
        time.sleep(1)


output = Path("results/validation")
output.mkdir(parents=True, exist_ok=True)

file = output / "s03_latency_validation.csv"

with file.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


print("\n=== SCIENTIFIC SUMMARY ===")

for service in ["account", "payment"]:

    baseline = [
        r["latency_ms"] for r in results
        if r["service"] == service
        and r["phase"] == "baseline"
    ]

    incident = [
        r["latency_ms"] for r in results
        if r["service"] == service
        and r["phase"] == "incident"
    ]

    recovery = [
        r["latency_ms"] for r in results
        if r["service"] == service
        and r["phase"] == "recovery"
    ]

    print(f"\nService: {service}")

    print(
        f"Baseline median: "
        f"{statistics.median(baseline):.2f} ms"
    )

    print(f"Incident maximum: {max(incident):.2f} ms")

    print(
        f"Recovery median: "
        f"{statistics.median(recovery):.2f} ms"
    )

    increase = (
        statistics.median(incident[-2:])
        - statistics.median(incident[:2])
    )

    print(f"Progressive increase: {increase:.2f} ms")

    assert increase > 300, (
        f"{service}: insufficient latency increase"
    )

    assert statistics.median(recovery) < (
        statistics.median(baseline) + 250
    ), f"{service}: recovery not confirmed"


print(f"\nResults saved: {file}")
print("S03 VALIDATED SUCCESSFULLY")
