from src.decision_engine.priority_engine import PriorityEngine


PLAYBOOKS = {

    "cpu_percent": {
        "symptom": "CPU saturation",
        "action": "review_cpu_capacity",
        "recommendation": (
            "Analyser les processus consommateurs et "
            "envisager une augmentation des ressources CPU."
        ),
        "verification": "Verifier la baisse du CPU et de la latence.",
    },

    "memory_mb": {
        "symptom": "Memory saturation",
        "action": "controlled_restart_review",
        "recommendation": (
            "Rechercher une fuite memoire et envisager "
            "un redemarrage controle apres validation."
        ),
        "verification": "Verifier la stabilisation de la memoire.",
    },

    "latency_p95_ms": {
        "symptom": "High latency",
        "action": "inspect_dependencies",
        "recommendation": (
            "Examiner les dependances du service et "
            "identifier les appels ralentis."
        ),
        "verification": "Verifier le retour de la latence p95 a la normale.",
    },

    "error_rate_percent": {
        "symptom": "HTTP errors",
        "action": "dependency_health_check",
        "recommendation": (
            "Verifier la disponibilite des services "
            "dependants et analyser les erreurs HTTP."
        ),
        "verification": "Verifier la diminution du taux d'erreur.",
    },

    "unknown": {
        "symptom": "Unknown degradation",
        "action": "manual_investigation",
        "recommendation": (
            "Examiner les metriques et les logs avant intervention."
        ),
        "verification": "Identifier une cause probable.",
    },
}


class RecommendationEngine:

    def __init__(self):
        self.priority_engine = PriorityEngine()

    def recommend(
        self,
        service,
        signal_type,
        dominant_metric="unknown",
        probability=None,
        horizon_seconds=None,
    ):

        priority = self.priority_engine.prioritize(
            service=service,
            signal_type=signal_type,
            probability=probability,
            horizon_seconds=horizon_seconds,
        )

        playbook = PLAYBOOKS.get(
            dominant_metric,
            PLAYBOOKS["unknown"],
        )

        return {
            **priority,
            **playbook,
            "target_service": service,
            "execution_mode": "simulation",
            "human_approval_required": True,
            "action_executed": False,
        }


if __name__ == "__main__":

    import json

    engine = RecommendationEngine()

    result = engine.recommend(
        service="account",
        signal_type="detected_anomaly",
        dominant_metric="memory_mb",
    )

    print("=== RECOMMENDATION ENGINE ===")

    print(json.dumps(result, indent=2))

    assert result["priority"] == "P1"
    assert result["action_executed"] is False

    print("\nRECOMMENDATION ENGINE: PASS")
