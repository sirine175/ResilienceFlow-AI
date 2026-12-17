import argparse
import asyncio
import csv
import json
import random
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

import httpx

from traffic_generator import OPERATIONS


BASE = "http://127.0.0.1"

PORTS = {
    "auth": 8001,
    "customer": 8002,
    "account": 8003,
    "payment": 8004,
    "transfer": 8005,
    "notification": 8006
}

SCENARIOS = {
    "S01": ("normal", []),
    "S02": ("traffic_burst", []),
    "S03": ("latency", ["account", "customer", "auth"]),
    "S04": ("memory_leak", ["account", "customer", "payment"]),
    "S05": ("cpu_saturation", ["account", "customer", "payment"]),
    "S06": ("dependency_failure", ["account", "customer", "auth"])
}

PROFILES = {
    "pilot": (30, 60, 30),
    "full": (120, 480, 90)
}

FIELDS = [
    "run_id", "phase", "service",
    "start_epoch", "end_epoch",
    "status_code", "latency_ms", "error"
]


async def run_experiment(scenario, seed, profile, experiment=None):

    rng = random.Random(seed)

    mode, targets = SCENARIOS[scenario]
    target = rng.choice(targets) if targets else None

    intensity = (
        rng.choice([0.6, 0.8, 1.0])
        if target else None
    )

    if profile == "pilot" and target:
        intensity = 1.0

    baseline, incident, recovery = PROFILES[
        "pilot" if profile == "smoke" else profile
    ]

    normal_rate = rng.choice([2, 3, 4])
    burst_rate = (
        rng.choice([24, 32, 40])
        if scenario == "S02"
        else normal_rate
    )

    if experiment is not None:

        if experiment["scenario"] != scenario:
            raise ValueError("Scenario mismatch")

        if experiment["seed"] != seed:
            raise ValueError("Seed mismatch")

        mode = experiment["mode"]
        target = experiment["target"]
        intensity = experiment["intensity"]

        if experiment["concurrency"] != 32:
            raise ValueError("Unsupported concurrency")

        normal_rate = experiment["normal_rate"]
        burst_rate = experiment["burst_rate"]

        baseline = experiment["baseline_seconds"]
        incident = experiment["incident_seconds"]
        recovery = experiment["recovery_seconds"]

        if not 1 <= normal_rate <= burst_rate <= 50:
            raise ValueError("Invalid traffic rate")

        if not all(
            1 <= d <= 900
            for d in [baseline, incident, recovery]
        ):
            raise ValueError("Invalid duration")

        if target and incident + 20 > 900:
            raise ValueError("Fault duration exceeds limit")

    run_id = f"{scenario}_{seed}_{uuid.uuid4().hex[:8]}"

    output = Path("data/raw/experiments") / run_id
    output.mkdir(parents=True, exist_ok=False)

    rows = []
    phases = []

    metadata = {
        "run_id": run_id,
        "scenario": scenario,
        "seed": seed,
        "profile": profile,
        "mode": mode,
        "root_cause": target,
        "intensity": intensity,
        "normal_rate": normal_rate,
        "burst_rate": burst_rate,
        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "phases": phases,
        "fault_start_epoch": None,
        "fault_end_epoch": None,
        "status": "running",
        "experiment_id": (
            experiment["experiment_id"]
            if experiment else None
        ),
        "split": (
            experiment["split"]
            if experiment else None
        ),
        "planned_config": experiment
    }

    print(f"\n=== EXPERIMENT {run_id} ===", flush=True)
    print(f"Mode: {mode} | Target: {target}")
    print(f"Intensity: {intensity}")

    fault_url = (
        f"{BASE}:{PORTS[target]}/simulation/fault"
        if target else None
    )

    fault_attempted = False
    completed = False

    limits = httpx.Limits(
        max_connections=32,
        max_keepalive_connections=0
    )

    try:

        async with httpx.AsyncClient(
            timeout=15, limits=limits, trust_env=False
        ) as client:

            async with httpx.AsyncClient(
                timeout=10,
                trust_env=False,
                limits=httpx.Limits(
                    max_keepalive_connections=0
                )
            ) as control:

                for service, port in PORTS.items():

                    response = await control.get(
                        f"{BASE}:{port}/simulation/fault"
                    )
                    response.raise_for_status()

                    if response.json()["mode"] != "normal":
                        raise RuntimeError(
                            f"Active fault on {service}"
                        )

                async def send(operation, phase):

                    service, method, port, path, payload = operation

                    started_epoch = time.time()
                    started = time.perf_counter()

                    status = 0
                    error = ""

                    try:
                        response = await client.request(
                            method,
                            f"{BASE}:{port}{path}",
                            json=payload
                        )

                        status = response.status_code

                    except httpx.RequestError as exc:
                        error = type(exc).__name__

                    rows.append({
                        "run_id": run_id,
                        "phase": phase,
                        "service": service,
                        "start_epoch": started_epoch,
                        "end_epoch": time.time(),
                        "status_code": status,
                        "latency_ms": round(
                            (time.perf_counter() - started)
                            * 1000, 3
                        ),
                        "error": error
                    })

                async def traffic_phase(
                    phase, duration, rate
                ):

                    print(
                        f"\n{phase.upper()} | "
                        f"{duration}s | {rate} req/s",
                        flush=True
                    )

                    pending = set()
                    started = time.monotonic()

                    record = {
                        "phase": phase,
                        "start_epoch": time.time(),
                        "planned_duration": duration,
                        "target_rate": rate
                    }

                    phases.append(record)

                    try:

                        for second in range(duration):

                            count = max(
                                1,
                                round(
                                    rate * rng.uniform(0.8, 1.2)
                                )
                            )

                            offsets = sorted(
                                rng.random()
                                for _ in range(count)
                            )

                            for offset in offsets:

                                scheduled = (
                                    started + second + offset
                                )

                                await asyncio.sleep(
                                    max(
                                        0,
                                        scheduled - time.monotonic()
                                    )
                                )

                                operation = rng.choices(
                                    OPERATIONS,
                                    weights=[15, 25, 15, 30, 15],
                                    k=1
                                )[0]

                                if len(pending) >= 32:

                                    rows.append({
                                        "run_id": run_id,
                                        "phase": phase,
                                        "service": operation[0],
                                        "start_epoch": time.time(),
                                        "end_epoch": time.time(),
                                        "status_code": 0,
                                        "latency_ms": "",
                                        "error": "client_capacity"
                                    })

                                    continue

                                task = asyncio.create_task(
                                    send(operation, phase)
                                )

                                pending.add(task)
                                task.add_done_callback(
                                    pending.discard
                                )

                            if (second + 1) % 10 == 0:
                                print(
                                    f"{phase}: "
                                    f"{second + 1}/{duration}s",
                                    flush=True
                                )

                        await asyncio.sleep(
                            max(
                                0,
                                started + duration
                                - time.monotonic()
                            )
                        )

                        record["traffic_end_epoch"] = time.time()

                    finally:

                        if pending:
                            await asyncio.gather(
                                *list(pending),
                                return_exceptions=True
                            )

                        record["end_epoch"] = time.time()

                try:

                    await traffic_phase(
                        "baseline", baseline, normal_rate
                    )

                    if fault_url:

                        fault_attempted = True

                        metadata["fault_command_epoch"] = time.time()

                        response = await control.post(
                            fault_url,
                            json={
                                "mode": mode,
                                "intensity": intensity,
                                "duration_seconds": incident + 20
                            }
                        )

                        response.raise_for_status()

                        metadata["fault_start_epoch"] = time.time()

                    await traffic_phase(
                        "observation" if scenario == "S01"
                        else "incident",
                        incident,
                        burst_rate
                    )

                finally:

                    if fault_attempted:

                        response = await control.delete(
                            fault_url
                        )
                        response.raise_for_status()

                        metadata["fault_end_epoch"] = time.time()

                        print("Fault reset successfully")

                await traffic_phase(
                    "recovery", recovery, normal_rate
                )

                completed = True

    finally:

        metadata["status"] = (
            "completed" if completed else "incomplete"
        )

        metadata["end_epoch"] = time.time()
        metadata["request_count"] = len(rows)

        with (output / "requests.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        with (output / "metadata.json").open(
            "w", encoding="utf-8"
        ) as f:

            json.dump(metadata, f, indent=2)

    print("\n=== EXPERIMENT SUMMARY ===")

    print(f"Run ID: {run_id}")
    print(f"Scenario: {scenario}")
    print(f"Status: {metadata['status']}")
    print(f"Requests: {len(rows)}")

    print(
        "Success:",
        sum(
            200 <= r["status_code"] < 300
            for r in rows
        )
    )

    print(
        "HTTP 5xx:",
        sum(r["status_code"] >= 500 for r in rows)
    )

    print(
        "Client errors/drops:",
        sum(r["status_code"] == 0 for r in rows)
    )

    print(f"Output: {output}")

    return run_id


async def main(args):

    scenarios = (
        list(SCENARIOS)
        if args.scenario == "all"
        else [args.scenario]
    )

    plan = [
        (
            scenario,
            args.seed + repeat * 100
            + int(scenario[1:])
        )
        for repeat in range(args.repeats)
        for scenario in scenarios
    ]

    random.Random(args.seed).shuffle(plan)

    print(f"Planned experiments: {len(plan)}")

    for index, (scenario, seed) in enumerate(plan, 1):

        print(f"\nRun {index}/{len(plan)}")

        await run_experiment(
            scenario, seed, args.profile
        )

    print("\nEXPERIMENT BATCH COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["all"] + list(SCENARIOS),
        default="S04"
    )

    parser.add_argument(
        "--profile",
        choices=["pilot", "full"],
        default="pilot"
    )

    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not 1 <= args.repeats <= 100:
        parser.error("Repeats must be between 1 and 100")

    asyncio.run(main(args))
