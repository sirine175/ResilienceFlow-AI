import numpy as np
import pandas as pd

METRIC_FLOORS = {
    "cpu_percent": 1.0,
    "memory_mb": 4.0,
    "latency_p95_ms": 25.0,
    "error_rate_percent": 1.0,
}


def build_metric_evidence(baseline, incident):

    evidence = []

    for service, current in incident.groupby("service"):

        normal = baseline[
            baseline.service.eq(service)
        ]

        deviations = {}

        for metric, floor in METRIC_FLOORS.items():

            reference = normal[metric].dropna()

            if len(reference) < 3:
                continue

            median = reference.median()

            mad = (
                reference - median
            ).abs().median()

            scale = max(
                1.4826 * mad,
                floor,
            )

            deviations[metric] = (
                (current[metric] - median) / scale
            ).clip(lower=0)

        if not deviations:
            continue

        changes = pd.DataFrame(deviations)

        signal = changes.max(axis=1)

        valid = signal.dropna()

        if valid.empty:
            continue

        strength = float(valid.quantile(0.90))

        alerts = signal.ge(3)

        if strength < 3 or not alerts.any():
            continue

        evidence.append({
            "service": service,
            "severity": strength,
            "dominant_metric": str(changes.quantile(0.90).idxmax()),
            "first_alert_epoch": int(
                current.loc[alerts, "epoch"].min()
            ),
        })

    if not evidence:
        return []

    maximum = max(
        item["severity"]
        for item in evidence
    )

    for item in evidence:
        item["severity"] /= maximum

    return evidence

