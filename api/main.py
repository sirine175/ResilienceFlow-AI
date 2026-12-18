from fastapi import FastAPI, HTTPException

from src.rca.dependency_graph import DependencyGraph

app = FastAPI(
    title="ResilienceFlow AI",
    description="AIOps platform for banking microservices",
    version="1.0.0",
)

graph = DependencyGraph()


@app.get("/health")
def health():
    return {
        "application": "ResilienceFlow AI",
        "status": "healthy",
        "graph_ready": True,
        "monitored_services": len(graph.services()),
    }


@app.get("/graph")
def get_graph():
    return graph.to_dict()


@app.get("/graph/{node}/impact")
def get_impact(node: str):

    if node not in graph.nodes:

        raise HTTPException(
            status_code=404,
            detail="Unknown graph node",
        )

    return {
        "node": node,
        "node_type": graph.nodes[node]["type"],
        "direct_dependencies": graph.direct_dependencies(node),
        "direct_callers": graph.direct_callers(node),
        "potentially_affected": graph.potentially_affected(node),
        "impact_distances": graph.impact_distances(node),
    }

import pandas as pd
from pydantic import BaseModel

from src.rca.diagnostic_engine import RootCauseAnalyzer
from src.rca.metric_evidence import build_metric_evidence


analyzer = RootCauseAnalyzer()


class MetricSample(BaseModel):

    service: str
    epoch: int
    cpu_percent: float | None = None
    memory_mb: float | None = None
    latency_p95_ms: float | None = None
    error_rate_percent: float | None = None


class DiagnosisRequest(BaseModel):

    baseline: list[MetricSample]
    incident: list[MetricSample]


@app.post("/diagnosis")
def diagnose(request: DiagnosisRequest):

    if not request.baseline or not request.incident:

        raise HTTPException(
            status_code=400,
            detail="Baseline and incident observations required",
        )

    baseline = pd.DataFrame([
        sample.model_dump()
        for sample in request.baseline
    ])

    incident = pd.DataFrame([
        sample.model_dump()
        for sample in request.incident
    ])

    for frame in [baseline, incident]:

        if not frame.service.isin(graph.services()).all():

            raise HTTPException(
                status_code=400,
                detail="Unknown microservice",
            )

        if frame.duplicated(["service", "epoch"]).any():

            raise HTTPException(
                status_code=400,
                detail="Duplicate observations",
            )

    if baseline.epoch.max() >= incident.epoch.min():

        raise HTTPException(
            status_code=400,
            detail="Baseline must precede incident",
        )

    evidence = build_metric_evidence(
        baseline, incident
    )

    primary = sorted(
        evidence,
        key=lambda row: (
            -row["severity"],
            row["service"],
        ),
    )

    alternative = analyzer.rank(evidence)

    for item in primary:

        item["potentially_affected"] = (
            graph.potentially_affected(item["service"])
        )

    return {
        "status": (
            "diagnosis_available"
            if primary else "no_significant_deviation"
        ),
        "selected_method": "metric_deviation",
        "probable_root_cause": (
            primary[0]["service"]
            if primary else None
        ),
        "primary_ranking": primary,
        "graph_based_ranking": alternative,
        "graph_root_cause": (
            alternative[0]["service"]
            if alternative else None
        ),
    }

from src.decision_engine.recommendation_engine import RecommendationEngine

recommendation_engine = RecommendationEngine()


class DecisionRequest(BaseModel):

    service: str
    signal_type: str
    dominant_metric: str = "unknown"
    probability: float | None = None
    horizon_seconds: int | None = None


@app.post("/decision")
def get_decision(request: DecisionRequest):

    try:

        return recommendation_engine.recommend(
            **request.model_dump()
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

from api.replay import router as replay_router

app.include_router(replay_router)

from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/dashboard", include_in_schema=False)
def dashboard():

    path = (
        Path(__file__).resolve().parents[1]
        / "dashboard"
        / "index.html"
    )

    return FileResponse(path)

from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/dashboard", include_in_schema=False)
def dashboard():

    path = (
        Path(__file__).resolve().parents[1]
        / "dashboard"
        / "index.html"
    )

    return FileResponse(path)

from api.live import router as live_router

app.include_router(live_router)
