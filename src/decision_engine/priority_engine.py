from pathlib import Path
from math import isfinite
import json

from src.rca.dependency_graph import DependencyGraph


class PriorityEngine:

    def __init__(self):

        root = Path(__file__).resolve().parents[2]

        self.criticality = json.loads(
            (root / "config" / "business_criticality.json")
            .read_text(encoding="utf-8-sig")
        )

        self.graph = DependencyGraph()

    def prioritize(
        self,
        service,
        signal_type,
        probability=None,
        horizon_seconds=None,
    ):

        if service not in self.criticality:
            raise ValueError("Unknown microservice")

        if signal_type == "detected_anomaly":

            urgency = 1.0

        elif signal_type == "predicted_risk":

            if horizon_seconds not in [60, 180, 300]:
                raise ValueError("Invalid prediction horizon")

            if (
                probability is None
                or not isfinite(probability)
                or not 0 <= probability <= 1
            ):
                raise ValueError("Invalid probability")

            proximity = (
                300 - horizon_seconds
            ) / 240

            urgency = (
                0.60
                + 0.20 * proximity
                + 0.20 * probability
            )

        else:
            raise ValueError("Unknown signal type")

        criticality = self.criticality[service] / 5

        affected = self.graph.potentially_affected(
            service
        )

        impact = sum(
            self.criticality[node]
            for node in affected
        ) / sum(self.criticality.values())

        score = 100 * (
            0.50 * urgency
            + 0.30 * criticality
            + 0.20 * impact
        )

        if score >= 80:
            priority = "P1"
            level = "Critical"
        elif score >= 65:
            priority = "P2"
            level = "High"
        elif score >= 45:
            priority = "P3"
            level = "Medium"
        else:
            priority = "P4"
            level = "Low"

        return {
            "service": service,
            "signal_type": signal_type,
            "priority": priority,
            "level": level,
            "priority_score": round(score, 2),
            "business_criticality": self.criticality[service],
            "technical_urgency": round(urgency, 4),
            "potential_impact": round(impact, 4),
            "potentially_affected": affected,
            "prediction_probability": probability,
            "prediction_horizon_seconds": horizon_seconds,
        }


if __name__ == "__main__":

    engine = PriorityEngine()

    examples = [
        {
            "service": "account",
            "signal_type": "detected_anomaly",
        },
        {
            "service": "payment",
            "signal_type": "predicted_risk",
            "probability": 0.72,
            "horizon_seconds": 60,
        },
        {
            "service": "notification",
            "signal_type": "predicted_risk",
            "probability": 0.12,
            "horizon_seconds": 300,
        },
    ]

    print("=== BUSINESS PRIORITY ENGINE ===")

    for example in examples:

        result = engine.prioritize(**example)

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

    print("\nPRIORITY ENGINE: PASS")
