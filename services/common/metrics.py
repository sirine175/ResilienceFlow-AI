import time
from services.common.structured_logs import log_request

from fastapi import Request, Response
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)


HTTP_REQUESTS = Counter(
    "bank_http_requests_total",
    "Total HTTP requests",
    ["service", "method", "endpoint", "status"]
)

HTTP_LATENCY = Histogram(
    "bank_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["service", "method", "endpoint"],
    buckets=(
        0.005, 0.01, 0.025, 0.05,
        0.1, 0.25, 0.5, 1,
        2, 5, 10, 20
    )
)

TRANSACTIONS = Counter(
    "bank_transactions_total",
    "Successful banking transactions",
    ["service", "transaction_type"]
)


def instrument_app(app, service_name):

    @app.middleware("http")
    async def monitor_requests(
        request: Request,
        call_next
    ):
        if request.url.path.startswith("/simulation/"):
            return await call_next(request)

        if request.url.path in {
            "/metrics", "/health", "/docs",
            "/openapi.json", "/redoc"
        }:
            return await call_next(request)

        start = time.perf_counter()
        status = 500

        try:
            response = await call_next(request)
            status = response.status_code

            return response

        finally:
            duration = time.perf_counter() - start

            route = request.scope.get("route")
            endpoint = getattr(
                route, "path", "unmatched"
            )

            HTTP_REQUESTS.labels(
                service=service_name,
                method=request.method,
                endpoint=endpoint,
                status=str(status)
            ).inc()

            HTTP_LATENCY.labels(
                service=service_name,
                method=request.method,
                endpoint=endpoint
            ).observe(duration)

            log_request(
                service_name,
                request.method,
                endpoint,
                status,
                duration
            )

            if (
                request.method == "POST"
                and 200 <= status < 300
                and endpoint in {"/payments", "/transfers"}
            ):
                transaction_type = (
                    "payment"
                    if endpoint == "/payments"
                    else "transfer"
                )

                TRANSACTIONS.labels(
                    service=service_name,
                    transaction_type=transaction_type
                ).inc()

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(
            content=generate_latest(),
            headers={
                "Content-Type": CONTENT_TYPE_LATEST
            }
        )
