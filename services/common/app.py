import os
from datetime import datetime, timezone

from fastapi import FastAPI

SERVICE_NAME = os.getenv("SERVICE_NAME", "common")
SERVICE_VERSION = os.getenv("SERVICE_VERSION", "1.0.0")

app = FastAPI(
    title=f"ResilienceFlow - {SERVICE_NAME}",
    description="ResilienceFlow AI Banking Microservice",
    version=SERVICE_VERSION
)


@app.get("/")
def home():
    return {
        "project": "ResilienceFlow AI",
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "service": SERVICE_NAME,
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/info")
def info():
    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "environment": "simulation"
    }

from services.common.routes import build_router

app.include_router(build_router(SERVICE_NAME))

from services.common.metrics import instrument_app

instrument_app(app, SERVICE_NAME)

from services.common.faults import build_fault_router

app.include_router(build_fault_router())
