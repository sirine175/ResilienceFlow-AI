from math import isfinite

from src.rca.dependency_graph import DependencyGraph


class RootCauseAnalyzer:

    def __init__(self):

        self.graph = DependencyGraph()

    def rank(self, evidence):

        candidates = {}

        for item in evidence:

            service = item["service"]
            severity = float(item["severity"])
            first_alert = float(item["first_alert_epoch"])

            if service not in self.graph.services():
                raise ValueError(f"Unknown service: {service}")

            if service in candidates:
                raise ValueError(f"Duplicate service: {service}")

            if not isfinite(severity) or not 0 <= severity <= 1:
                raise ValueError("Severity must be between 0 and 1")

            if not isfinite(first_alert):
                raise ValueError("Invalid alert timestamp")

            if severity > 0:

                candidates[service] = {
                    "severity": severity,
                    "first_alert": first_alert,
                }

        if not candidates:
            return []

        earliest = min(
            item["first_alert"]
            for item in candidates.values()
        )

        latest = max(
            item["first_alert"]
            for item in candidates.values()
        )

        ranking = []

        for service, item in candidates.items():

            severity = item["severity"]

            if latest == earliest:
                temporal = 1.0
            else:
                temporal = 1 - (
                    (item["first_alert"] - earliest)
                    / (latest - earliest)
                )

            distances = self.graph.impact_distances(service)

            support = []

            for other, evidence_item in candidates.items():

                if other == service:
                    continue

                if (
                    other in distances
                    and evidence_item["first_alert"]
                    >= item["first_alert"]
                ):
                    support.append(other)

            propagation = (
                len(support) / (len(candidates) - 1)
                if len(candidates) > 1 else 0
            )

            score = (
                0.60 * severity
                + 0.25 * temporal
                + 0.15 * propagation
            )

            ranking.append({
                "service": service,
                "rca_score": round(score, 6),
                "severity": round(severity, 6),
                "temporal_score": round(temporal, 6),
                "propagation_score": round(propagation, 6),
                "supporting_services": sorted(support),
                "potentially_affected":
                    self.graph.potentially_affected(service),
            })

        return sorted(
            ranking,
            key=lambda row: (
                -row["rca_score"],
                row["service"],
            )
        )


if __name__ == "__main__":

    analyzer = RootCauseAnalyzer()

    evidence = [
        {
            "service": "customer",
            "severity": 0.85,
            "first_alert_epoch": 100,
        },
        {
            "service": "auth",
            "severity": 0.65,
            "first_alert_epoch": 110,
        },
        {
            "service": "payment",
            "severity": 0.70,
            "first_alert_epoch": 120,
        },
        {
            "service": "transfer",
            "severity": 0.60,
            "first_alert_epoch": 130,
        },
    ]

    ranking = analyzer.rank(evidence)

    print("=== ROOT CAUSE ANALYSIS ===")

    for index, item in enumerate(ranking, 1):

        print(
            f"Top {index} | "
            f"{item['service']} | "
            f"score={item['rca_score']:.4f}"
        )

        print(
            "  Supporting services:",
            item["supporting_services"]
        )

    assert ranking[0]["service"] == "customer"

    assert analyzer.rank([]) == []

    print("\nProbable root cause:", ranking[0]["service"])
    print("RCA ENGINE: PASS")
