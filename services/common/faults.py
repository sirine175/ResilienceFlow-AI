import asyncio
import mmap
import time
import logging

from threading import Lock, Thread, Event
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


lock = Lock()
control_lock = Lock()

worker = None
stop_event = None

MAX_MEMORY_MB = 128
MAX_CPU_LOAD = 0.80
CHUNK_SIZE = 4 * 1024 * 1024

state = {
    "mode": "normal",
    "intensity": 0.0,
    "started_at": 0.0,
    "duration_seconds": 0
}


class FaultConfig(BaseModel):

    mode: Literal[
        "normal",
        "latency",
        "dependency_failure",
        "memory_leak",
        "cpu_saturation"
    ]

    intensity: float = Field(
        default=0.5, ge=0, le=1
    )

    duration_seconds: int = Field(
        default=60, ge=1, le=900
    )


def current_fault():

    with lock:

        elapsed = time.monotonic() - state["started_at"]

        if elapsed >= state["duration_seconds"]:
            state["mode"] = "normal"
            state["intensity"] = 0.0

        return dict(state)


def resource_worker(mode, intensity, duration, event):

    started = time.monotonic()
    allocated = []

    try:

        while not event.is_set():

            elapsed = time.monotonic() - started

            if elapsed >= duration:
                break

            progress = min(elapsed / duration, 1.0)

            if mode == "memory_leak":

                target = int(
                    MAX_MEMORY_MB * 1024 * 1024
                    * intensity * progress
                )

                while (
                    len(allocated) * CHUNK_SIZE
                    + CHUNK_SIZE <= target
                ):

                    if event.is_set():
                        break

                    block = mmap.mmap(-1, CHUNK_SIZE)

                    for offset in range(0, CHUNK_SIZE, 4096):
                        block[offset] = 1

                    allocated.append(block)

                event.wait(0.25)

            elif mode == "cpu_saturation":

                duty_cycle = (
                    MAX_CPU_LOAD * intensity * progress
                )

                cycle = 0.1
                busy_time = cycle * duty_cycle

                end = time.perf_counter() + busy_time

                while (
                    time.perf_counter() < end
                    and not event.is_set()
                ):
                    _ = sum(i * i for i in range(500))

                event.wait(max(0, cycle - busy_time))

            else:
                break

    except Exception:
        logging.exception("Resource simulation failed")

    finally:

        for block in allocated:
            block.close()


def stop_resource_worker():

    global worker, stop_event

    if stop_event is not None:
        stop_event.set()

    if worker is not None:
        worker.join()

    worker = None
    stop_event = None


async def apply_fault():

    fault = current_fault()

    if fault["mode"] == "normal":
        return

    elapsed = time.monotonic() - fault["started_at"]

    progress = min(
        elapsed / max(fault["duration_seconds"], 1),
        1.0
    )

    if fault["mode"] == "latency":

        delay = 1.5 * fault["intensity"] * progress

        await asyncio.sleep(delay)

    elif fault["mode"] == "dependency_failure":

        raise HTTPException(
            status_code=503,
            detail="Simulated dependency failure"
        )


def build_fault_router():

    router = APIRouter(
        prefix="/simulation/fault",
        tags=["Chaos Engineering"]
    )

    @router.post("")
    def configure_fault(config: FaultConfig):

        global worker, stop_event

        with control_lock:

            stop_resource_worker()

            with lock:

                state.update({
                    "mode": config.mode,
                    "intensity": config.intensity,
                    "started_at": time.monotonic(),
                    "duration_seconds": config.duration_seconds
                })

            if config.mode in {
                "memory_leak",
                "cpu_saturation"
            }:

                stop_event = Event()

                worker = Thread(
                    target=resource_worker,
                    args=(
                        config.mode,
                        config.intensity,
                        config.duration_seconds,
                        stop_event
                    ),
                    daemon=True
                )

                worker.start()

        return {
            "status": "configured",
            "mode": config.mode,
            "intensity": config.intensity,
            "duration_seconds": config.duration_seconds
        }

    @router.get("")
    def fault_status():

        fault = current_fault()

        return {
            "mode": fault["mode"],
            "intensity": fault["intensity"]
        }

    @router.delete("")
    def reset_fault():

        with control_lock:

            stop_resource_worker()

            with lock:

                state.update({
                    "mode": "normal",
                    "intensity": 0.0,
                    "started_at": 0.0,
                    "duration_seconds": 0
                })

        return {"status": "reset", "mode": "normal"}

    return router
