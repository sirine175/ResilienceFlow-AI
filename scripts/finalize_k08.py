from pathlib import Path
import json
import pandas as pd

ROOT = Path("results")
FIG = ROOT / "figures/k08"
IF = ROOT / "validation/iforest"
E1 = ROOT / "validation/e1_comparison"
READY = ROOT / "validation/ml_readiness"

with open(
    FIG / "e1_final_figure_manifest.json",
    encoding="utf-8"
) as f:
    figure_manifest = json.load(f)

with open(
    IF / "training_summary.json",
    encoding="utf-8"
) as f:
    training = json.load(f)

with open(
    IF / "calibrated_thresholds.json",
    encoding="utf-8"
) as f:
    calibration = json.load(f)

with open(
    E1 / "comparison_summary.json",
    encoding="utf-8"
) as f:
    comparison = json.load(f)

for report in [
    figure_manifest,
    training,
    calibration,
    comparison
]:
    assert report["status"] == "passed"
    assert report["test_accessed"] is False

png = sorted(FIG.glob("fig*.png"))
svg = sorted(FIG.glob("fig*.svg"))

assert len(png) == 21
assert len(svg) == 21

assert {p.stem for p in png} == {
    p.stem for p in svg
}

assert all(
    p.stat().st_size > 0
    for p in png + svg
)

models = list(
    Path("models/iforest/trained").glob("*.joblib")
)

assert len(models) == 12

assert training["models_trained"] == 12
assert calibration["calibrated_models"] == 12

# Load actual results

metrics = pd.read_csv(
    E1 / "comparison_metrics.csv"
)

events = pd.read_csv(
    E1 / "comparison_event_summary.csv"
)

correlations = pd.read_csv(
    FIG / "strong_correlation_summary.csv"
)

features = pd.read_csv(
    READY / "iforest_feature_selection.csv"
)

abstentions = pd.read_csv(
    FIG / "baseline_abstention_diagnostic.csv"
)

triggers = pd.read_csv(
    FIG / "first_classical_alert_criteria.csv"
)

assert len(triggers) == 16

# Create report index

lines = [
    "# K08 - Scientific evidence and report index",
    "",
    "## 1. Scientific objective",
    "",
    "Compare unsupervised anomaly detection with",
    "classical monitoring thresholds.",
    "",
    "## 2. Experimental configuration",
    "",
    "- Six banking microservices.",
    "- 4958 main reference observations.",
    "- 1296 strict reference observations.",
    "- 48 training experiments represented.",
    "- 12 Isolation Forest models.",
    "- 200 trees per model.",
    "- 216 samples per tree.",
    "- Random seed: 42.",
    "- Median imputation fitted on Train.",
    "- Calibration: S01 validation observations.",
    "- Calibration quantile: 95%.",
    "",
    "## 3. Selected features",
    "",
    "| Service | Candidate count | Selected count |",
    "|---|---:|---:|"
]

for service, frame in features.groupby("service"):

    selected = frame["selected"].astype(
        str
    ).str.lower().eq("true").sum()

    lines.append(
        f"| {service} | {len(frame)} | {selected} |"
    )

lines.extend([
    "",
    "## 4. Observation-level evaluation",
    "",
    "| Protocol | Method | Precision | Recall | F1 | FPR | Coverage |",
    "|---|---|---:|---:|---:|---:|---:|"
])

for r in metrics[
    metrics["scope"].eq("global")
].itertuples():

    lines.append(
        f"| {r.protocol} | {r.method} | "
        f"{r.precision:.2%} | {r.recall:.2%} | "
        f"{r.f1:.2%} | {r.false_positive_rate:.2%} | "
        f"{r.coverage:.2%} |"
    )

lines.extend([
    "",
    "## 5. Event-level evaluation",
    "",
    "| Protocol | Method | Detected | Mean delay | Median delay |",
    "|---|---|---:|---:|---:|"
])

for r in events.itertuples():

    lines.append(
        f"| {r.protocol} | {r.method} | "
        f"{int(r.detected)}/{int(r.events)} | "
        f"{r.mean_delay_seconds:.3f} s | "
        f"{r.median_delay_seconds:.2f} s |"
    )

lines.extend([
    "",
    "## 6. Feature correlation analysis",
    "",
    "| Service | Features | Strong pairs | Percentage |",
    "|---|---:|---:|---:|"
])

for r in correlations.itertuples():

    lines.append(
        f"| {r.service} | {r.features} | "
        f"{r.strong_pairs} | "
        f"{r.strong_pair_percent:.2f}% |"
    )

lines.extend([
    "",
    "## 7. Classical monitoring abstentions",
    "",
    "| Criterion | Unknown among abstentions |",
    "|---|---:|"
])

for r in abstentions.itertuples():

    lines.append(
        f"| {r.criterion} | "
        f"{r.unknown_among_abstentions} |"
    )

lines.extend([
    "",
    "## 8. First classical alert criteria",
    "",
    "| Scenario | Service | Delay (s) | Criteria |",
    "|---|---|---:|---|"
])

for r in triggers.itertuples():

    criteria = str(
        r.triggering_criteria
    ).replace("|", ", ")

    lines.append(
        f"| {r.scenario} | {r.service} | "
        f"{r.delay_seconds} | {criteria} |"
    )

lines.extend([
    "",
    "## 9. Architecture decision",
    "",
    "Provisional choice: Isolation Forest Strict",
    "combined with classical threshold monitoring.",
    "",
    "The hybrid detector must be implemented and",
    "evaluated separately before deployment claims.",
    "",
    "Main models remain experimental references.",
    "",
    "## 10. Scientific limitations",
    "",
    "- Simulated banking infrastructure.",
    "- Development-stage validation results.",
    "- Temporally correlated observations.",
    "- Only four validation experiments per fault scenario.",
    "- Injection labels are experimental proxy labels.",
    "- Calibration and evaluation share some run identities.",
    "- Classical coverage depends on its abstention policy.",
    "- Indirect service anomalies are not fully labelled.",
    "- Correlation does not establish causality.",
    "- Test partition remains locked.",
    "",
    "## 11. Complete figure catalogue",
    "",
    "| Figure | PNG | SVG |",
    "|---|---|---|"
])

for path in png:

    lines.append(
        f"| {path.stem} | "
        f"[PNG](../{path.as_posix()}) | "
        f"[SVG](../{path.with_suffix('.svg').as_posix()}) |"
    )

lines.extend([
    "",
    "## 12. Evidence directories",
    "",
    "- results/validation/ml_readiness/",
    "- results/validation/iforest/",
    "- results/validation/e1_comparison/",
    "- results/figures/k08/",
    "- models/iforest/trained/",
    "",
    "## 13. Related documentation",
    "",
    "- k07_full_corpus_validation.md",
    "- k08_e1_scientific_results.md",
    "",
    "## 14. Conclusion",
    "",
    "K08 development-stage evaluation completed.",
    "Final generalization assessment remains pending.",
    "",
    "Next phase: K09 - Supervised prediction."
])

path = Path("docs/k08_scientific_evidence_index.md")

path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("Models verified:", len(models))
print("PNG figures verified:", len(png))
print("SVG figures verified:", len(svg))
print("Scientific report:", path)
print("Test accessed: False")
print("K08 SCIENTIFIC EVIDENCE: PASS")
