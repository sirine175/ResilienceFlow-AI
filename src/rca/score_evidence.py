import numpy as np


def build_evidence(observations):

    frame = observations.copy()

    frame = frame.dropna(
        subset=["anomaly_score", "threshold"]
    )

    frame = frame[
        np.isfinite(frame.anomaly_score)
        & np.isfinite(frame.threshold)
        & frame.threshold.lt(1)
        & frame.anomaly_score.gt(frame.threshold)
    ].copy()

    if frame.empty:
        return []

    frame["excess"] = (
        (frame.anomaly_score - frame.threshold)
        / (1 - frame.threshold)
    ).clip(0, 1)

    grouped = frame.groupby("service").agg(
        severity=("excess", "max"),
        first_alert_epoch=("epoch", "min"),
    ).reset_index()

    maximum = grouped.severity.max()

    if maximum <= 0:
        return []

    grouped["severity"] = grouped.severity / maximum

    return grouped.to_dict("records")
