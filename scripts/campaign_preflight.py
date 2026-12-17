import json
import math
import shutil

from pathlib import Path
from collections import Counter

import httpx


plan = json.loads(
    Path("config/experiment_plan.json").read_text(
        encoding="utf-8-sig"
    )
)

services = {
    "auth": 8001,
    "customer": 8002,
    "account": 8003,
    "payment": 8004,
    "transfer": 8005,
    "notification": 8006
}

assert len(plan) == 120

assert len({
    e["seed"] for e in plan
}) == 120

assert len({
    e["experiment_id"] for e in plan
}) == 120

assert Counter(
    e["split"] for e in plan
) == {
    "train": 72,
    "validation": 24,
    "test": 24
}

assert Counter(
    e["scenario"] for e in plan
) == {
    f"S0{i}": 20
    for i in range(1, 7)
}

print("\n=== EXPERIMENT PLAN ===")
print("Plan integrity: PASS")
print(f"Experiments: {len(plan)}")

maximum_requests = 0
duration = 0

for e in plan:

    normal_max = math.ceil(
        e["normal_rate"] * 1.2
    )

    burst_max = math.ceil(
        e["burst_rate"] * 1.2
    )

    maximum_requests += (
        normal_max * (
            e["baseline_seconds"]
            + e["recovery_seconds"]
        )
        + burst_max * e["incident_seconds"]
    )

    duration += e["expected_duration_seconds"]

print(f"Nominal hours: {duration / 3600:.2f}")
print(f"Maximum offered requests: {maximum_requests}")

with httpx.Client(
    timeout=10,
    trust_env=False,
    limits=httpx.Limits(
        max_keepalive_connections=0
    )
) as client:

    print("\n=== MICROSERVICES ===")

    for service, port in services.items():

        base = f"http://127.0.0.1:{port}"

        health = client.get(f"{base}/health")
        health.raise_for_status()

        fault = client.get(
            f"{base}/simulation/fault"
        )

        fault.raise_for_status()

        assert fault.json()["mode"] == "normal", (
            f"Active fault: {service}"
        )

        print(f"{service:15} | healthy | normal")

    print("\n=== PROMETHEUS ===")

    response = client.get(
        "http://127.0.0.1:9090/api/v1/query",
        params={
            "query": 'up{job="banking-microservices"}'
        }
    )

    response.raise_for_status()

    result = response.json()

    assert result["status"] == "success"

    active = {
        item["metric"]["target_service"]
        for item in result["data"]["result"]
        if float(item["value"][1]) == 1.0
    }

    assert active == set(services), (
        f"Unexpected active targets: {active}"
    )

    print(f"Active targets: {len(active)}/6")

    print("\n=== BANKING BALANCE ===")

    response = client.get(
        "http://127.0.0.1:8003/accounts/101"
    )

    response.raise_for_status()

    account = response.json()

    balance = int(account["balance_cents"])

    required = maximum_requests + 1000

    print(f"Source account balance: {balance} cents")
    print(f"Conservative requirement: {required} cents")

    assert balance >= required, (
        "Insufficient conservative balance reserve"
    )

    print("Balance reserve: PASS")


print("\n=== DISK SPACE ===")

free_gib = shutil.disk_usage(
    Path.cwd()
).free / (1024 ** 3)

print(f"Free disk space: {free_gib:.2f} GiB")

assert free_gib >= 5, (
    "Insufficient disk space"
)

print("Disk space: PASS")

print("\n=== PREFLIGHT SUMMARY ===")
print("Plan: PASS")
print("Microservices: PASS")
print("Prometheus: PASS")
print("Banking balance: PASS")
print("Storage: PASS")

print("\nCAMPAIGN PREFLIGHT PASSED")
