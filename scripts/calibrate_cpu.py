import csv
import time
import statistics

from pathlib import Path

import httpx
from prometheus_client.parser import (
    text_string_to_metric_families
)


BASE = "http://127.0.0.1:8002"
FAULT_URL = f"{BASE}/simulation/fault"

STEP = 5
rows = []

with httpx.Client(timeout=10, trust_env=False, limits=httpx.Limits(max_keepalive_connections=0)) as client:

    def sample_cpu():

        response = client.get(f"{BASE}/metrics")
        response.raise_for_status()

        for family in text_string_to_metric_families(
            response.text
        ):
            for sample in family.samples:

                if sample.name == "process_cpu_seconds_total":
                    return time.monotonic(), sample.value

        raise RuntimeError("CPU metric not found")

    def measure(phase, duration):

        previous_time, previous_cpu = sample_cpu()

        for second in range(STEP, duration + 1, STEP):

            time.sleep(STEP)

            current_time, current_cpu = sample_cpu()

            cpu = 100 * (
                current_cpu - previous_cpu
            ) / (
                current_time - previous_time
            )

            rows.append({
                "phase": phase,
                "elapsed_seconds": second,
                "cpu_percent": round(cpu, 3)
            })

            print(
                f"{phase:10} | "
                f"{second:3}s | "
                f"CPU={cpu:6.2f}%",
                flush=True
            )

            previous_time = current_time
            previous_cpu = current_cpu

    status = client.get(FAULT_URL)
    status.raise_for_status()

    if status.json()["mode"] != "normal":
        raise RuntimeError("Customer has an active fault")

    print("\n=== BASELINE ===")
    measure("baseline", 20)

    try:

        print("\n=== CPU INJECTION ===")

        response = client.post(
            FAULT_URL,
            json={
                "mode": "cpu_saturation",
                "intensity": 1.0,
                "duration_seconds": 120
            }
        )

        response.raise_for_status()

        measure("incident", 100)

    finally:

        print("\n=== RESET ===")
        client.delete(FAULT_URL).raise_for_status()

    print("\n=== RECOVERY ===")
    measure("recovery", 30)


output = Path("results/validation/cpu_calibration.csv")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n=== CPU CALIBRATION SUMMARY ===")

summary = {}

for phase in ["baseline", "incident", "recovery"]:

    values = [
        r["cpu_percent"]
        for r in rows
        if r["phase"] == phase
    ]

    summary[phase] = values

    print(
        f"{phase:10} | "
        f"mean={statistics.mean(values):.2f}% | "
        f"max={max(values):.2f}%"
    )

baseline = statistics.mean(summary["baseline"])
incident_max = max(summary["incident"])
recovery = statistics.mean(summary["recovery"][-2:])

increase_ok = incident_max >= 50
recovery_ok = recovery <= baseline + 5

print("\nCPU increase:", "PASS" if increase_ok else "REVIEW")
print("CPU recovery:", "PASS" if recovery_ok else "REVIEW")

print(f"Results saved: {output}")

if increase_ok and recovery_ok:
    print("CPU CALIBRATION PASSED")
else:
    print("CPU CALIBRATION NEEDS REVIEW")
