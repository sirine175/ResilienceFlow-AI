from pathlib import Path
from functools import lru_cache
from threading import RLock
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from src.data_engineering.live_features import (
    collect_live,
    prepare_features,
    METRICS,
)

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_models():

    calibration = json.loads(
        (ROOT / "results/validation/iforest/calibrated_thresholds.json")
        .read_text(encoding="utf-8")
    )

    selected = json.loads(
        (ROOT / "results/validation/k11/selected_models.json")
        .read_text(encoding="utf-8")
    )

    detectors = {}

    for service, info in calibration["thresholds"]["strict"].items():

        path = ROOT / (
            f"models/iforest/trained/{service}_strict_iforest.joblib"
        )

        assert hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == info["model_sha256"]

        detectors[service] = (
            joblib.load(path),
            info["threshold"],
        )

    predictors = {
        int(item["horizon_seconds"]): (
            item["algorithm"],
            joblib.load(ROOT / item["artifact"]),
        )
        for item in selected["models"]
    }

    return calibration, detectors, predictors


def current_safe(row, reference):

    required = [
        row.cpu_percent,
        row.memory_mb,
        row.latency_p95_ms,
        row.request_throughput,
        reference,
    ]

    if not np.isfinite(required).all():
        return False

    if row.availability != 1:
        return False

    if row.request_throughput < 0.5:
        error_safe = True
    else:
        error_safe = (
            pd.notna(row.error_rate_percent)
            and row.error_rate_percent < 5
        )

    return bool(
        row.cpu_percent < 50
        and row.memory_mb - reference < 64
        and row.latency_p95_ms < 750
        and error_safe
    )


def score_latest(latest, references):

    calibration, detectors, predictors = load_models()

    records = []

    for _, row in latest.iterrows():

        service = row.service

        record = {
            "service": service,
            "epoch": int(row.epoch),
            **{m: row[m] for m in METRICS},
            "anomaly_score": None,
            "anomaly_alert": None,
        }

        artifact, threshold = detectors[service]

        record["threshold"] = threshold

        raw = row[artifact["features"]].to_frame().T.astype(float)

        current_metrics = [
            col for col in artifact["features"]
            if "_60s_" not in col
        ]

        quality = (
            row.availability == 1
            and row.cpu_percent_60s_coverage
                >= calibration["minimum_cpu_history"]
            and raw.notna().mean(axis=1).iloc[0]
                >= calibration["minimum_feature_completeness"]
            and not np.isinf(raw.to_numpy()).any()
            and raw[current_metrics].notna().all(axis=1).iloc[0]
        )

        if quality:

            matrix = artifact["imputer"].transform(raw)

            score = float(
                -artifact["model"].score_samples(matrix)[0]
            )

            record["anomaly_score"] = score

            record["anomaly_alert"] = int(
                score > threshold
            )

        eligible = current_safe(
            row,
            references.get(service, np.nan),
        )

        record["prediction_eligible"] = eligible

        for horizon, (algorithm, model) in predictors.items():

            record[f"risk_{horizon}s"] = None
            record[f"alert_{horizon}s"] = None

            if not eligible:
                continue

            inputs = row[
                model["input_features"]
            ].to_frame().T

            # Preserve numeric data types and service category.
            for col in model["input_features"]:
                if col != "service":
                    inputs[col] = pd.to_numeric(
                        inputs[col],
                        errors="coerce",
                    )

            matrix = model["preprocessor"].transform(
                inputs
            )

            if algorithm == "logistic_regression":

                value = model["model"].decision_function(
                    matrix
                ).reshape(-1, 1)

            else:

                probability = model["model"].predict_proba(
                    matrix
                )[:, 1]

                probability = np.clip(
                    probability, 1e-6, 1 - 1e-6
                )

                value = np.log(
                    probability / (1 - probability)
                ).reshape(-1, 1)

            probability = float(
                model["probability_calibrator"]
                .predict_proba(value)[0, 1]
            )

            record[f"risk_{horizon}s"] = probability

            record[f"alert_{horizon}s"] = int(
                probability >= model["decision_threshold"]
            )

        records.append(record)

    return records


class LiveMonitor:

    def __init__(self):

        self.lock = RLock()
        self.baseline = None
        self.references = None
        self.reference_epoch = None
        self.history = {}

    def start(self):

        with self.lock:

            raw = collect_live()
            features = prepare_features(raw)

            end = int(features.epoch.max())

            baseline = features[
                features.epoch.gt(end - 120)
            ].copy()

            essential = [
                "cpu_percent",
                "memory_mb",
                "latency_p95_ms",
                "request_throughput",
                "error_rate_percent",
            ]

            references = {}

            for service, frame in baseline.groupby("service"):

                if (
                    frame[essential].count().lt(3).any()
                    or not frame.availability.eq(1).all()
                ):

                    raise ValueError(
                        f"Insufficient normal reference for {service}. "
                        "Keep normal traffic running and retry."
                    )

                references[service] = float(
                    frame.memory_mb.median()
                )

            assert len(references) == 6

            self.baseline = baseline
            self.references = references
            self.reference_epoch = end
            self.history = {}

            return self._response(features)

    def _response(self, features):

        epoch = int(features.epoch.max())

        latest = features[
            features.epoch.eq(epoch)
        ]

        for record in score_latest(
            latest, self.references
        ):

            key = (
                record["epoch"],
                record["service"],
            )

            self.history[key] = record

        self.history = {
            key: record
            for key, record in self.history.items()
            if key[0] >= epoch - 300
        }

        recent = features[
            features.epoch.gt(self.reference_epoch)
        ]

        data = pd.concat(
            [self.baseline, recent],
            ignore_index=True,
        )

        records = []

        for _, row in data.iterrows():

            record = {
                "epoch": int(row.epoch),
                "service": row.service,
                "phase": (
                    "baseline"
                    if row.epoch <= self.reference_epoch
                    else "live"
                ),
                **{m: row[m] for m in METRICS},
            }

            key = (record["epoch"], record["service"])

            record.update(self.history.get(key, {}))

            records.append(record)

        observations = json.loads(
            pd.DataFrame(records).to_json(
                orient="records"
            )
        )

        return {
            "mode": "live",
            "reference_epoch": self.reference_epoch,
            "latest_epoch": epoch,
            "sampling_seconds": 10,
            "observations": observations,
        }

    def snapshot(self):

        with self.lock:

            if self.baseline is None:
                raise ValueError(
                    "Initialize the normal reference first"
                )

            features = prepare_features(
                collect_live()
            )

            return self._response(features)
