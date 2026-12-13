# K04 - Observability and Monitoring

## Implementation

- Prometheus monitoring for six banking microservices.
- Automatic scraping every 10 seconds.
- Persistent time-series storage.
- Seven reusable PromQL indicators.
- Structured JSON application logs.
- HTTP request counters and latency histograms.
- Successful banking transaction counters.

## Metrics

- Availability
- Process CPU utilization
- Resident memory
- P95 latency
- HTTP request throughput
- HTTP 5xx error rate
- Banking transaction throughput

## Validation

- Six Prometheus targets UP.
- Successful monitoring smoke traffic.
- HTTP 200 and 404 events recorded as JSON.
- 16 automated tests passed.
- Test duration: 13.94 seconds.
- One non-blocking Starlette deprecation warning.

## Limitations

- CPU and memory metrics describe Python processes.
- Native Uvicorn logs remain unstructured.
- Centralized log ingestion is not implemented yet.
- Missing metric series must not be confused with zero.
