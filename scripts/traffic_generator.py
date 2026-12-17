import argparse
import asyncio
import csv
import random
import time
import uuid

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx


BASE = "http://127.0.0.1"

OPERATIONS = [
    ("customer", "GET", 8002, "/customers/1", None),
    ("account", "GET", 8003, "/accounts/101", None),
    ("auth", "POST", 8001, "/auth/verify",
     {"customer_id": 1}),
    ("payment", "POST", 8004, "/payments",
     {
         "customer_id": 1,
         "account_id": 101,
         "amount_cents": 1
     }),
    ("transfer", "POST", 8005, "/transfers",
     {
         "customer_id": 1,
         "source_account": 101,
         "target_account": 102,
         "amount_cents": 1
     })
]


async def generate(args):

    rng = random.Random(args.seed)
    run_id = uuid.uuid4().hex[:12]

    results = []
    pending = set()
    offered = Counter()

    phases = [
        ("baseline", args.baseline, args.rate),
        ("incident", args.incident, args.burst_rate),
        ("recovery", args.recovery, args.rate)
    ]

    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency
    )

    async with httpx.AsyncClient(
        timeout=15,
        limits=limits
    ) as client:

        for port in range(8001, 8007):

            response = await client.get(
                f"{BASE}:{port}/simulation/fault"
            )

            response.raise_for_status()

            if response.json()["mode"] != "normal":
                raise RuntimeError(
                    f"Active fault on port {port}"
                )

        async def send(operation, phase):

            service, method, port, path, payload = operation

            start = time.perf_counter()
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

            results.append({
                "run_id": run_id,
                "seed": args.seed,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "phase": phase,
                "service": service,
                "status_code": status,
                "latency_ms": round(
                    (time.perf_counter() - start) * 1000,
                    3
                ),
                "error": error
            })

        for phase, duration, rate in phases:

            print(
                f"\n=== {phase.upper()} "
                f"| target={rate} req/s ===",
                flush=True
            )

            started = time.monotonic()

            for second in range(duration):

                count = max(
                    1,
                    round(rate * rng.uniform(0.8, 1.2))
                )

                offsets = sorted(
                    rng.random() for _ in range(count)
                )

                for offset in offsets:

                    scheduled = started + second + offset

                    await asyncio.sleep(
                        max(0, scheduled - time.monotonic())
                    )

                    operation = rng.choices(
                        OPERATIONS,
                        weights=[15, 25, 15, 30, 15],
                        k=1
                    )[0]

                    offered[phase] += 1

                    if len(pending) >= args.concurrency:

                        results.append({
                            "run_id": run_id,
                            "seed": args.seed,
                            "timestamp": datetime.now(
                                timezone.utc
                            ).isoformat(),
                            "phase": phase,
                            "service": operation[0],
                            "status_code": 0,
                            "latency_ms": "",
                            "error": "client_capacity"
                        })

                        continue

                    task = asyncio.create_task(
                        send(operation, phase)
                    )

                    pending.add(task)
                    task.add_done_callback(pending.discard)

                if second % 10 == 0:
                    print(
                        f"{phase}: {second}/{duration}s "
                        f"| offered={offered[phase]}",
                        flush=True
                    )

            await asyncio.sleep(
                max(0, started + duration - time.monotonic())
            )

        if pending:
            await asyncio.gather(*list(pending))

    output = Path("results/validation")
    output.mkdir(parents=True, exist_ok=True)

    file = output / f"traffic_{run_id}.csv"

    with file.open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n=== TRAFFIC SUMMARY ===")

    for phase, duration, rate in phases:

        rows = [
            r for r in results
            if r["phase"] == phase
        ]

        success = sum(
            200 <= r["status_code"] < 300
            for r in rows
        )

        errors = sum(
            r["status_code"] >= 500
            for r in rows
        )

        dropped = sum(
            r["error"] == "client_capacity"
            for r in rows
        )

        print(
            f"{phase}: "
            f"offered={offered[phase]}, "
            f"offered_rps={offered[phase]/duration:.2f}, "
            f"success={success}, "
            f"HTTP_5xx={errors}, "
            f"dropped={dropped}"
        )

    print(f"\nResults saved: {file}")
    print("TRAFFIC EXPERIMENT COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=int, default=2)
    parser.add_argument("--burst-rate", type=int, default=12)
    parser.add_argument("--baseline", type=int, default=30)
    parser.add_argument("--incident", type=int, default=40)
    parser.add_argument("--recovery", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=24)

    args = parser.parse_args()

    if not (
        1 <= args.rate <= args.burst_rate <= 50
        and 1 <= args.concurrency <= 32
        and all(
            1 <= duration <= 900
            for duration in [
                args.baseline,
                args.incident,
                args.recovery
            ]
        )
    ):
        parser.error("Invalid traffic or duration limits")

    asyncio.run(generate(args))
