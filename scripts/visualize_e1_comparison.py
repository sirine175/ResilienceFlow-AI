from pathlib import Path
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

SOURCE = Path("results/validation/e1_comparison")
OUT = Path("results/figures/k08")
DOCS = Path("docs")

OUT.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

METHODS = [
    "thresholds",
    "iforest_main",
    "iforest_strict"
]

NAMES = {
    "thresholds": "Classique",
    "iforest_main": "IF Main",
    "iforest_strict": "IF Strict"
}

COLORS = {
    "thresholds": "#64748B",
    "iforest_main": "#28658C",
    "iforest_strict": "#8055A5"
}

SCENARIOS = ["S03", "S04", "S05", "S06"]

SCENARIO_NAMES = [
    "Latence",
    "Memoire",
    "CPU",
    "Dependance"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False
})

generated = []

def save(fig, name):

    fig.tight_layout()

    for ext in ["png", "svg"]:

        path = OUT / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        assert path.stat().st_size > 0

    plt.close(fig)
    generated.append(name)

    print(f"Saved: {name}.png / .svg")


print("=== E1 FINAL SCIENTIFIC FIGURES ===")

# 1. Load validated results

metrics = pd.read_csv(
    SOURCE / "comparison_metrics.csv"
)

events = pd.read_csv(
    SOURCE / "comparison_event_details.csv"
)

event_summary = pd.read_csv(
    SOURCE / "comparison_event_summary.csv"
)

scenario_summary = pd.read_csv(
    SOURCE / "comparison_by_scenario.csv"
)

correlations = pd.read_csv(
    OUT / "strong_feature_correlations.csv"
)

observations = pd.read_parquet(
    SOURCE / "comparison_annotated_observations.parquet"
)

with open(
    SOURCE / "comparison_summary.json",
    encoding="utf-8"
) as f:
    comparison = json.load(f)

assert comparison["status"] == "passed"
assert comparison["test_accessed"] is False

assert len(observations) == 3192
assert len(events) == 96
assert len(correlations) == 174

global_metrics = metrics[
    metrics["scope"].eq("global")
]

common = global_metrics[
    global_metrics["protocol"].eq("common")
].set_index("method").reindex(METHODS)

operational = global_metrics[
    global_metrics["protocol"].eq("operational")
].set_index("method").reindex(METHODS)

assert common["evaluated"].eq(1104).all()

x = np.arange(3)
width = 0.24

# ==================================================
# FIGURE 14 - GLOBAL PERFORMANCE
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

columns = ["precision", "recall", "f1"]

for i, method in enumerate(METHODS):

    values = common.loc[
        method, columns
    ].to_numpy(dtype=float)

    bars = ax.bar(
        x + (i-1)*width,
        values,
        width,
        label=NAMES[method],
        color=COLORS[method]
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.1%}" for v in values],
        fontsize=9,
        padding=4
    )

ax.set_xticks(
    x, ["Precision", "Recall", "F1-score"]
)

ax.set_ylim(0, 1.15)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylabel("Performance")
ax.set_title("Comparaison des performances - corpus commun")
ax.legend()
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)

save(fig, "fig14_e1_global_performance")

# ==================================================
# FIGURE 15 - CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

vmax = common[
    ["tn", "fp", "fn", "tp"]
].max().max()

for ax, method in zip(axes, METHODS):

    row = common.loc[method]

    matrix = np.array([
        [row["tn"], row["fp"]],
        [row["fn"], row["tp"]]
    ], dtype=int)

    ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=vmax
    )

    for i in range(2):
        for j in range(2):

            value = matrix[i, j]

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=17,
                color="white" if value > vmax/2 else "black"
            )

    ax.set_xticks([0, 1], ["Normal", "Faute"])
    ax.set_yticks([0, 1], ["Normal", "Faute"])
    ax.set_xlabel("Decision")
    ax.set_ylabel("Verite terrain")
    ax.set_title(NAMES[method])

fig.suptitle(
    "Matrices de confusion - 1104 observations communes"
)

save(fig, "fig15_e1_confusion_matrices")

# ==================================================
# FIGURE 16 - DETECTION DELAYS BY SCENARIO
# ==================================================

fig, ax = plt.subplots(figsize=(11, 6))

x4 = np.arange(4)

for i, method in enumerate(METHODS):

    frame = scenario_summary[
        scenario_summary["protocol"].eq("operational")
        & scenario_summary["method"].eq(method)
    ].set_index("scenario").reindex(SCENARIOS)

    values = frame[
        "mean_delay_seconds"
    ].to_numpy(dtype=float)

    bars = ax.bar(
        x4 + (i-1)*width,
        values,
        width,
        color=COLORS[method],
        label=NAMES[method]
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.1f}" for v in values],
        fontsize=9,
        padding=4
    )

ax.set_xticks(x4, SCENARIO_NAMES)
ax.set_ylabel("Delai moyen (secondes)")
ax.set_title("Delai de detection par type de perturbation")
ax.set_ylim(0, 520)
ax.legend()
ax.grid(axis="y", alpha=0.18)

save(fig, "fig16_e1_delay_by_scenario")

# ==================================================
# FIGURE 17 - RECALL VS FALSE POSITIVE RATE
# ==================================================

fig, ax = plt.subplots(figsize=(8, 6))

for method in METHODS:

    row = common.loc[method]

    fpr = row["false_positive_rate"]
    recall = row["recall"]

    ax.scatter(
        fpr,
        recall,
        s=150,
        color=COLORS[method],
        label=NAMES[method]
    )

    ax.annotate(
        f"{NAMES[method]}\nRecall: {recall:.1%}",
        (fpr, recall),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=10
    )

ax.set_xlim(-0.01, 0.15)
ax.set_ylim(0, 1)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_xlabel("Taux de faux positifs")
ax.set_ylabel("Rappel")
ax.set_title("Compromis sensibilite et fausses alertes")
ax.grid(alpha=0.18)

save(fig, "fig17_e1_recall_fpr_tradeoff")

# ==================================================
# FIGURE 18 - DETECTION DELAY DISTRIBUTION
# ==================================================

operational_events = events[
    events["protocol"].eq("operational")
].copy()

assert len(operational_events) == 48

fig, ax = plt.subplots(figsize=(9, 6))

distributions = [
    operational_events.loc[
        operational_events["method"].eq(method),
        "detection_delay_seconds"
    ].dropna().to_numpy()
    for method in METHODS
]

bp = ax.boxplot(
    distributions,
    patch_artist=True,
    showmeans=True
)

for patch, method in zip(bp["boxes"], METHODS):

    patch.set_facecolor(COLORS[method])
    patch.set_alpha(0.55)

rng = np.random.default_rng(42)

for i, values in enumerate(distributions):

    jitter = rng.uniform(-0.08, 0.08, len(values))

    ax.scatter(
        np.full(len(values), i+1) + jitter,
        values,
        color=COLORS[METHODS[i]],
        alpha=0.7,
        s=24
    )

ax.set_xticks(
    [1, 2, 3],
    [NAMES[m] for m in METHODS]
)

ax.set_ylabel("Delai de detection (secondes)")
ax.set_title("Distribution des delais - 16 incidents par methode")
ax.grid(axis="y", alpha=0.18)

save(fig, "fig18_e1_detection_delay_boxplot")

# ==================================================
# FIGURE 19 - COVERAGE AND ABSTENTION
# ==================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

coverage = operational[
    "coverage"
].to_numpy(dtype=float)

labels = [NAMES[m] for m in METHODS]

ax.barh(
    labels,
    coverage,
    color="#28658C",
    label="Decision disponible"
)

ax.barh(
    labels,
    1-coverage,
    left=coverage,
    color="#CBD5E1",
    label="Abstention"
)

for i, value in enumerate(coverage):

    ax.text(
        value/2, i, f"{value:.2%}",
        va="center",
        ha="center",
        color="white",
        fontweight="bold"
    )

    ax.text(
        value+(1-value)/2,
        i,
        f"{1-value:.2%}",
        va="center",
        ha="center"
    )

ax.set_xlim(0, 1)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_xlabel("Proportion des observations annotees")
ax.set_title("Couverture operationnelle - 3192 observations")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27))

save(fig, "fig19_e1_operational_coverage")

# ==================================================
# FIGURE 20 - PAIRED EVENT TIMELINES
# ==================================================

paired = operational_events.pivot(
    index=["scenario", "run_id", "service"],
    columns="method",
    values="detection_delay_seconds"
).reset_index().sort_values(
    ["scenario", "run_id"]
)

assert len(paired) == 16

paired["strict_gain_vs_classic_seconds"] = (
    paired["thresholds"] - paired["iforest_strict"]
)

paired["main_gain_vs_classic_seconds"] = (
    paired["thresholds"] - paired["iforest_main"]
)

paired.to_csv(
    OUT / "e1_paired_event_delays.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(12, 10))

positions = np.arange(len(paired))

for i, method in enumerate(METHODS):

    ax.scatter(
        paired[method],
        positions + (i-1)*0.15,
        color=COLORS[method],
        s=55,
        label=NAMES[method]
    )

ax.set_yticks(
    positions,
    [
        f"{r.scenario} | {r.run_id} | {r.service}"
        for r in paired.itertuples()
    ],
    fontsize=8
)

ax.invert_yaxis()

ax.set_xlabel(
    "Temps depuis le premier echantillon de faute (s)"
)

ax.set_title(
    "Chronologie comparee des premieres alertes"
)

ax.set_xlim(left=0)
ax.legend()
ax.grid(axis="x", alpha=0.2)

save(fig, "fig20_e1_event_detection_timeline")

# ==================================================
# FIGURE 21 - STRONG CORRELATIONS
# ==================================================

services = [
    "account", "auth", "customer",
    "notification", "payment", "transfer"
]

with open(
    "results/validation/ml_readiness/"
    "iforest_feature_manifest.json",
    encoding="utf-8"
) as f:
    feature_manifest = json.load(f)

corr_rows = []

for service in services:

    n = feature_manifest["services"][service][
        "selected_count"
    ]

    count = int(
        correlations["service"].eq(service).sum()
    )

    possible_pairs = n*(n-1)//2

    corr_rows.append({
        "service": service,
        "features": n,
        "strong_pairs": count,
        "possible_pairs": possible_pairs,
        "strong_pair_percent": (
            100*count/possible_pairs
        )
    })

corr_report = pd.DataFrame(corr_rows)

assert corr_report["strong_pairs"].sum() == 174

corr_report.to_csv(
    OUT / "strong_correlation_summary.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 5.5))

bars = ax.bar(
    corr_report["service"],
    corr_report["strong_pairs"],
    color="#8055A5"
)

ax.bar_label(
    bars,
    labels=[
        f"{r.strong_pairs}\n({r.strong_pair_percent:.1f}%)"
        for r in corr_report.itertuples()
    ],
    padding=4,
    fontsize=10
)

ax.set_ylabel("Nombre de paires fortement correlees")
ax.set_title("Redondance des caracteristiques par microservice")
ax.set_ylim(0, corr_report["strong_pairs"].max()*1.35)
ax.grid(axis="y", alpha=0.18)

save(fig, "fig21_strong_correlations_by_service")

# ==================================================
# 9. DIAGNOSTIC OF CLASSICAL ABSTENTIONS
# ==================================================

criteria = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

abstentions = observations[
    observations["thresholds"].isna()
]

abstention_report = pd.DataFrame([
    {
        "criterion": col,
        "unknown_among_abstentions": int(
            abstentions[col].isna().sum()
        )
    }
    for col in criteria
])

abstention_report.to_csv(
    OUT / "baseline_abstention_diagnostic.csv",
    index=False
)

# First classical alert and triggering criteria

first_alert_rows = []

positive = observations[
    observations["ground_truth"].eq(1)
]

for keys, frame in positive.groupby(
    ["run_id", "scenario", "service"]
):

    frame = frame.sort_values("epoch")

    alerts = frame[
        frame["thresholds"].eq(1).fillna(False)
    ]

    if alerts.empty:
        continue

    first = alerts.iloc[0]

    triggers = [
        col for col in criteria
        if pd.notna(first[col]) and first[col] == 1
    ]

    first_alert_rows.append({
        "run_id": keys[0],
        "scenario": keys[1],
        "service": keys[2],
        "delay_seconds": int(
            first["epoch"] - frame["epoch"].min()
        ),
        "triggering_criteria": "|".join(triggers)
    })

first_alert_report = pd.DataFrame(first_alert_rows)

first_alert_report.to_csv(
    OUT / "first_classical_alert_criteria.csv",
    index=False
)

# ==================================================
# 10. REPORT-READY SCIENTIFIC SUMMARY
# ==================================================

event_global = event_summary[
    event_summary["protocol"].eq("operational")
].set_index("method")

classic_delay = float(
    event_global.loc[
        "thresholds", "mean_delay_seconds"
    ]
)

strict_delay = float(
    event_global.loc[
        "iforest_strict", "mean_delay_seconds"
    ]
)

delay_gain = 100*(
    classic_delay-strict_delay
)/classic_delay

report = [
    "# K08 - Experimentation E1",
    "",
    "## Objectif",
    "",
    "Comparer la surveillance classique et Isolation Forest",
    "sur des perturbations bancaires controlees.",
    "",
    "## Protocole",
    "",
    "- Partition Validation : 24 experiences.",
    "- Corpus annote : 3192 observations.",
    "- Corpus commun : 1104 observations.",
    "- Incidents directement injectes : 16.",
    "- Calibration exclue de la classification.",
    "- Partition Test non consultee.",
    "",
    "## Performances sur le corpus commun",
    "",
    "| Methode | Precision | Recall | F1 | FPR |",
    "|---|---:|---:|---:|---:|"
]

for method in METHODS:

    r = common.loc[method]

    report.append(
        f"| {NAMES[method]} | "
        f"{r.precision:.2%} | "
        f"{r.recall:.2%} | "
        f"{r.f1:.2%} | "
        f"{r.false_positive_rate:.2%} |"
    )

report.extend([
    "",
    "## Resultats operationnels",
    "",
    "| Methode | Precision | Recall | F1 | FPR | Couverture |",
    "|---|---:|---:|---:|---:|---:|"
])

for method in METHODS:

    r = operational.loc[method]

    report.append(
        f"| {NAMES[method]} | "
        f"{r.precision:.2%} | "
        f"{r.recall:.2%} | "
        f"{r.f1:.2%} | "
        f"{r.false_positive_rate:.2%} | "
        f"{r.coverage:.2%} |"
    )

report.extend([
    "",
    "## Detection evenementielle",
    "",
    "| Methode | Incidents detectes | Delai moyen (s) | Delai median (s) |",
    "|---|---:|---:|---:|"
])

for method in METHODS:

    r = event_global.loc[method]

    report.append(
        f"| {NAMES[method]} | "
        f"{int(r.detected)}/{int(r.events)} | "
        f"{r.mean_delay_seconds:.3f} | "
        f"{r.median_delay_seconds:.2f} |"
    )

report.extend([
    "",
    "## Interpretation scientifique",
    "",
    f"Isolation Forest Strict reduit le delai moyen "
    f"de detection de {delay_gain:.2f}% par rapport "
    "aux seuils classiques.",
    "",
    "La methode classique reste plus rapide sur S06.",
    "Une architecture hybride est donc proposee.",
    "Elle devra faire l'objet d'une evaluation specifique.",
    "",
    "Les correlations de Spearman ont identifie "
    f"{len(correlations)} paires fortement correlees.",
    "La redondance doit etre etudiee sans assimiler "
    "correlation et causalite.",
    "",
    "## Limites scientifiques",
    "",
    "- Resultats de developpement sur Validation.",
    "- Observations temporelles correlees.",
    "- Seulement 4 experiences par scenario de faute.",
    "- Une injection ne garantit pas une anomalie observable immediate.",
    "- Les scores ne sont pas des probabilites de panne.",
    "- Les abstentions ne sont pas des decisions normales.",
    "- Aucun effet d'intervention metier encore demontre.",
    "- Le Test reste verrouille.",
    "",
    "## Figures",
    ""
])

for name in generated:
    report.append(f"- results/figures/k08/{name}.png")

report_path = DOCS / "k08_e1_scientific_results.md"

report_path.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

# ==================================================
# 11. VALIDATION
# ==================================================

assert len(generated) == 8

all_png = sorted(OUT.glob("fig*.png"))
all_svg = sorted(OUT.glob("fig*.svg"))

assert len(all_png) == 21
assert len(all_svg) == 21

summary = {
    "status": "passed",
    "experiment": "E1",
    "new_figures": generated,
    "new_figure_count": len(generated),
    "total_figures": len(all_png),
    "total_image_files": len(all_png) + len(all_svg),
    "strong_correlation_pairs": len(correlations),
    "strict_delay_reduction_percent": delay_gain,
    "report_document": str(report_path),
    "models_refitted": False,
    "thresholds_modified": False,
    "test_accessed": False
}

with open(
    OUT / "e1_final_figure_manifest.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== STRONG CORRELATIONS BY SERVICE ===")
print(corr_report.round(3).to_string(index=False))

print("\n=== CLASSICAL ABSTENTION DIAGNOSTIC ===")
print(abstention_report.to_string(index=False))

print("\n=== FIRST CLASSICAL ALERT CRITERIA ===")
print(
    first_alert_report[
        [
            "scenario",
            "service",
            "delay_seconds",
            "triggering_criteria"
        ]
    ].to_string(index=False)
)

print("\n=== FINAL REPORT SUMMARY ===")

print("New figures:", len(generated))
print("Total scientific figures:", len(all_png))
print("Total image files:", len(all_png)+len(all_svg))
print("Strict delay reduction:", round(delay_gain, 2), "%")
print("Report:", report_path)
print("Test accessed: False")

print("\nE1 FINAL SCIENTIFIC VISUALIZATION: PASS")
