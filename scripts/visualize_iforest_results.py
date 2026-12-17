from pathlib import Path
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE = Path("data/processed/banking")
READINESS = Path("results/validation/ml_readiness")
RESULTS = Path("results/validation/iforest")
OUT = Path("results/figures/k08")

OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

COLORS = {
    "main": "#28658C",
    "strict": "#8055A5"
}

SCENARIOS = {
    "S03": "Progressive latency",
    "S04": "Progressive memory degradation",
    "S05": "Progressive CPU load",
    "S06": "Dependency failure"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False
})

generated = []

def save_figure(fig, name):
    fig.tight_layout()

    for extension in ["png", "svg"]:
        path = OUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        assert path.stat().st_size > 0

    generated.append(name)
    plt.close(fig)

    print(f"Saved: {name}.png / .svg")


print("=== K08 SCIENTIFIC VISUALIZATION ===")

# 1. Load existing evaluation results

metrics = pd.read_csv(
    RESULTS / "evaluation_metrics.csv"
)

events = pd.read_csv(
    RESULTS / "event_detection_details.csv"
)

event_summary = pd.read_csv(
    RESULTS / "event_detection_summary.csv"
)

scores = pd.read_parquet(
    RESULTS / "evaluation_annotated_scores.parquet"
)

global_metrics = metrics[
    metrics["scope"].eq("global")
].set_index("cohort")

assert set(global_metrics.index) == {"main", "strict"}
assert len(scores) == 18144
assert len(events) == 32

# ==================================================
# FIGURE 1 - GLOBAL PERFORMANCE COMPARISON
# ==================================================

metric_names = [
    "precision",
    "recall",
    "f1",
    "false_positive_rate"
]

display_names = [
    "Precision",
    "Recall",
    "F1-score",
    "False positive rate"
]

x = np.arange(len(metric_names))
width = 0.34

fig, ax = plt.subplots(figsize=(10, 5.5))

for i, cohort in enumerate(["main", "strict"]):

    values = global_metrics.loc[
        cohort, metric_names
    ].to_numpy(dtype=float)

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        color=COLORS[cohort],
        label=cohort.capitalize()
    )

    ax.bar_label(
        bars,
        labels=[f"{v*100:.2f}%" for v in values],
        padding=4,
        fontsize=10
    )

ax.set_xticks(x, display_names)
ax.set_ylim(0, 1.10)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylabel("Performance")
ax.set_title("Isolation Forest performance on validation data")
ax.legend()
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)

save_figure(fig, "fig01_global_performance")

# ==================================================
# FIGURE 2 - CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.8)
)

vmax = global_metrics[
    ["tn", "fp", "fn", "tp"]
].max().max()

for ax, cohort in zip(axes, ["main", "strict"]):

    row = global_metrics.loc[cohort]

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
                j, i,
                str(value),
                ha="center",
                va="center",
                fontsize=17,
                fontweight="bold",
                color="white" if value > vmax/2 else "black"
            )

    ax.set_xticks([0, 1], ["Normal", "Fault"])
    ax.set_yticks([0, 1], ["Normal", "Fault"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Experimental ground truth")
    ax.set_title(
        f"{cohort.capitalize()} - n={matrix.sum()}"
    )

fig.suptitle("Confusion matrices on scored observations")

save_figure(fig, "fig02_confusion_matrices")

# ==================================================
# FIGURE 3 - DETECTION DELAYS
# ==================================================

scenario_order = list(SCENARIOS)

fig, ax = plt.subplots(figsize=(10, 5.5))

x = np.arange(len(scenario_order))

for i, cohort in enumerate(["main", "strict"]):

    frame = event_summary[
        event_summary["cohort"].eq(cohort)
    ].set_index("scenario").reindex(scenario_order)

    values = frame[
        "mean_delay_seconds"
    ].to_numpy(dtype=float)

    bars = ax.bar(
        x + (i-0.5)*width,
        values,
        width,
        color=COLORS[cohort],
        label=cohort.capitalize()
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.1f}s" for v in values],
        padding=4
    )

ax.set_xticks(
    x,
    ["Latency", "Memory", "CPU", "Dependency"]
)

ax.set_ylabel("Mean detection delay (seconds)")
ax.set_title("Detection delay by fault scenario")
ax.set_ylim(bottom=0, top=ax.get_ylim()[1]*1.15)
ax.legend()
ax.grid(axis="y", alpha=0.18)

save_figure(fig, "fig03_detection_delays")

# ==================================================
# FIGURES 4-9 - FEATURE CORRELATION HEATMAPS
# ==================================================

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

reference_keys = pd.read_parquet(
    READINESS / "iforest_train_reference_keys.parquet"
)

with open(
    READINESS / "iforest_feature_manifest.json",
    encoding="utf-8"
) as f:
    manifest = json.load(f)

assert manifest["status"] == "passed"

references = reference_keys[KEYS].merge(
    X,
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert references["_merge"].eq("both").all()
assert len(references) == 4958

correlation_rows = []

for number, (service, info) in enumerate(
    manifest["services"].items(),
    start=4
):

    features = info["selected_features"]

    subset = references.loc[
        references["service"].eq(service),
        features
    ]

    correlation = subset.corr(
        method="spearman"
    )

    assert correlation.shape == (
        len(features), len(features)
    )

    correlation.to_csv(
        OUT / f"correlation_{service}.csv"
    )

    fig, ax = plt.subplots(
        figsize=(15, 13)
    )

    im = ax.imshow(
        correlation.to_numpy(),
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        aspect="equal"
    )

    ax.set_xticks(
        np.arange(len(features)),
        labels=features,
        rotation=90,
        fontsize=7
    )

    ax.set_yticks(
        np.arange(len(features)),
        labels=features,
        fontsize=7
    )

    ax.set_title(
        f"Spearman feature correlation - "
        f"{service.capitalize()}\n"
        f"Train main references (n={len(subset)})"
    )

    colorbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.045,
        pad=0.03
    )

    colorbar.set_label("Spearman correlation coefficient")

    save_figure(
        fig,
        f"fig{number:02d}_correlation_{service}"
    )

    # Identify strongly correlated feature pairs

    for i in range(len(features)):
        for j in range(i+1, len(features)):

            value = correlation.iloc[i, j]

            if pd.notna(value) and abs(value) >= 0.90:

                correlation_rows.append({
                    "service": service,
                    "feature_1": features[i],
                    "feature_2": features[j],
                    "spearman": float(value)
                })

pd.DataFrame(
    correlation_rows,
    columns=[
        "service",
        "feature_1",
        "feature_2",
        "spearman"
    ]
).to_csv(
    OUT / "strong_feature_correlations.csv",
    index=False
)

# ==================================================
# FIGURES 10-13 - TEMPORAL ANOMALY SCORE CURVES
# ==================================================

examples = []

for number, (scenario, title) in enumerate(
    SCENARIOS.items(),
    start=10
):

    candidates = events[
        events["scenario"].eq(scenario)
        & events["cohort"].eq("main")
    ].sort_values(["run_id", "service"])

    assert len(candidates) == 4

    # Deterministic selection to avoid cherry-picking:
    # first experiment ordered by run_id.

    example = candidates.iloc[0]

    run_id = example["run_id"]
    service = example["service"]
    onset = example["first_injection_sample_epoch"]

    frame = scores[
        scores["run_id"].eq(run_id)
        & scores["service"].eq(service)
    ].copy()

    incident = frame[
        frame["ground_truth"].eq(1).fillna(False)
    ]

    assert not incident.empty

    incident_end = incident["epoch"].max() - onset

    fig, ax = plt.subplots(figsize=(12, 5.5))

    ax.axvspan(
        0,
        incident_end,
        color="#D97706",
        alpha=0.12,
        label="Observed fault interval"
    )

    for cohort in ["main", "strict"]:

        series = frame[
            frame["cohort"].eq(cohort)
        ].sort_values("epoch")

        t = series["epoch"].to_numpy() - onset

        y = series["anomaly_score"].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        threshold = float(
            series["threshold"].iloc[0]
        )

        ax.plot(
            t,
            y,
            color=COLORS[cohort],
            linewidth=1.7,
            label=f"{cohort.capitalize()} score"
        )

        ax.axhline(
            threshold,
            color=COLORS[cohort],
            linestyle="--",
            alpha=0.8,
            label=f"{cohort.capitalize()} threshold"
        )

        alerts = series[
            series["ground_truth"].eq(1).fillna(False)
            & series["anomaly_alert"].eq(1).fillna(False)
        ]

        if not alerts.empty:

            first = alerts.iloc[0]

            ax.scatter(
                first["epoch"] - onset,
                first["anomaly_score"],
                color=COLORS[cohort],
                marker="D",
                s=60,
                zorder=5
            )

    ax.axvline(
        0,
        color="#333333",
        linestyle=":",
        linewidth=1.3
    )

    ax.set_xlabel(
        "Time relative to first observed injection sample (s)"
    )

    ax.set_ylabel("Anomaly score")

    ax.set_title(
        f"{scenario} - {title}\n"
        f"Service: {service} | Run: {run_id}"
    )

    ax.legend(
        loc="best",
        fontsize=9,
        ncol=2
    )

    ax.grid(alpha=0.15)

    save_figure(
        fig,
        f"fig{number:02d}_temporal_{scenario.lower()}"
    )

    examples.append({
        "scenario": scenario,
        "run_id": run_id,
        "service": service
    })

# ==================================================
# PAIRED EVENT COMPARISON
# ==================================================

paired = events.pivot(
    index=["run_id", "scenario", "service"],
    columns="cohort",
    values="detection_delay_seconds"
).reset_index()

assert len(paired) == 16

paired["strict_delay_gain_seconds"] = (
    paired["main"] - paired["strict"]
)

paired.to_csv(
    OUT / "paired_event_comparison.csv",
    index=False
)

gain = paired[
    "strict_delay_gain_seconds"
].dropna()

print("\n--- PAIRED EVENT COMPARISON ---")
print("Strict faster:", int(gain.gt(0).sum()))
print("Main faster:", int(gain.lt(0).sum()))
print("Equal delays:", int(gain.eq(0).sum()))
print("Comparable events:", len(gain))

# ==================================================
# FINAL FIGURE MANIFEST
# ==================================================

assert len(generated) == 13

summary = {
    "status": "passed",
    "figures": generated,
    "figure_count": len(generated),
    "image_formats": ["png", "svg"],
    "png_dpi": 300,
    "correlation_method": "spearman",
    "correlation_partition": "train",
    "correlation_cohort": "main",
    "performance_partition": "validation",
    "strong_correlation_pairs": len(correlation_rows),
    "temporal_examples": examples,
    "temporal_selection": "first run_id per scenario",
    "models_refitted": False,
    "thresholds_modified": False,
    "test_accessed": False
}

with open(
    OUT / "figure_manifest.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL VISUALIZATION SUMMARY ===")
print("Scientific figures:", len(generated))
print("Image files:", len(generated)*2)
print("Strong correlation pairs:", len(correlation_rows))
print("Test accessed: False")
print("Output directory:", OUT)

print("\nK08 SCIENTIFIC VISUALIZATION: PASS")
