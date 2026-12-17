from pathlib import Path
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve
)

OUT = Path("results/validation/logistic_regression")
FIG = Path("results/figures/k09")

FIG.mkdir(parents=True, exist_ok=True)

HORIZONS = [60, 180, 300]
VARIANTS = ["standard", "balanced"]

COLORS = {
    "standard": "#28658C",
    "balanced": "#8055A5"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "legend.frameon": False
})

generated = []

print("=== K09 SCIENTIFIC VISUALIZATION ===")

with open(
    OUT / "evaluation_summary.json",
    encoding="utf-8"
) as f:
    summary = json.load(f)

assert summary["status"] == "passed"
assert summary["test_accessed"] is False

pred = pd.read_parquet(
    OUT / "evaluation_predictions.parquet"
)

metrics = pd.read_csv(
    OUT / "evaluation_metrics.csv"
)

global_metrics = pd.read_csv(
    OUT / "evaluation_global_metrics.csv"
)

events = pd.read_csv(
    OUT / "evaluation_event_details.csv"
)

reliability = pd.read_csv(
    OUT / "evaluation_reliability_bins.csv"
)

thresholds = pd.read_csv(
    OUT / "threshold_search.csv"
)

coefficients = pd.read_csv(
    OUT / "model_coefficients.csv"
)

assert pred["run_id"].nunique() == 12
assert pred["target"].notna().sum() == 10842
assert len(coefficients) == 396

known = pred[pred["target"].notna()].copy()

final = global_metrics[
    global_metrics["decision_mode"].eq("calibrated")
].copy()

assert len(final) == 6


def save(fig, name):

    fig.tight_layout()

    for ext in ["png", "svg"]:

        path = FIG / f"{name}.{ext}"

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


def subset(horizon, variant):

    return known[
        known["horizon_seconds"].eq(horizon)
        & known["variant"].eq(variant)
    ]


def metric(horizon, variant):

    return final[
        final["horizon_seconds"].eq(horizon)
        & final["variant"].eq(variant)
    ].iloc[0]


# ==================================================
# FIGURE 15 - ROC CURVES
# ==================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

for ax, horizon in zip(axes, HORIZONS):

    ax.plot(
        [0, 1], [0, 1],
        "--", color="gray",
        label="Random baseline"
    )

    for variant in VARIANTS:

        frame = subset(horizon, variant)

        fpr, tpr, _ = roc_curve(
            frame["target"],
            frame["calibrated_probability"]
        )

        auc = metric(horizon, variant)["roc_auc"]

        ax.plot(
            fpr, tpr,
            color=COLORS[variant],
            linewidth=2,
            label=f"{variant} AUC={auc:.3f}"
        )

    ax.set_title(f"Horizon {horizon}s")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.15)

fig.suptitle(
    "ROC curves - reserved evaluation runs"
)

save(fig, "fig15_lr_roc_curves")

# ==================================================
# FIGURE 16 - PRECISION RECALL
# ==================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

for ax, horizon in zip(axes, HORIZONS):

    prevalence = subset(
        horizon, "standard"
    )["target"].mean()

    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Prevalence={prevalence:.3f}"
    )

    for variant in VARIANTS:

        frame = subset(horizon, variant)

        precision, recall, _ = precision_recall_curve(
            frame["target"],
            frame["calibrated_probability"]
        )

        ap = metric(
            horizon, variant
        )["average_precision"]

        ax.plot(
            recall, precision,
            color=COLORS[variant],
            linewidth=2,
            label=f"{variant} AP={ap:.3f}"
        )

    ax.set_title(f"Horizon {horizon}s")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.15)

fig.suptitle(
    "Precision-Recall curves - reserved evaluation runs"
)

save(fig, "fig16_lr_precision_recall")

# ==================================================
# FIGURE 17 - PROBABILITY RELIABILITY
# ==================================================

fig, axes = plt.subplots(3, 2, figsize=(11, 14))

for i, horizon in enumerate(HORIZONS):

    for j, variant in enumerate(VARIANTS):

        ax = axes[i, j]

        ax.plot(
            [0, 1], [0, 1],
            "--", color="gray",
            label="Ideal calibration"
        )

        for column, color, name in [
            ("raw_probability", "#D97706", "Before"),
            ("calibrated_probability", "#8055A5", "After")
        ]:

            frame = reliability[
                reliability["horizon_seconds"].eq(horizon)
                & reliability["variant"].eq(variant)
                & reliability["probability_type"].eq(column)
            ].sort_values("bin")

            ax.plot(
                frame["mean_probability"],
                frame["observed_frequency"],
                color=color,
                marker="o",
                label=name
            )

            ax.scatter(
                frame["mean_probability"],
                frame["observed_frequency"],
                s=15 + 85 * (
                    frame["observations"]
                    / frame["observations"].max()
                ),
                color=color,
                alpha=0.5
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{horizon}s - {variant}")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.15)

fig.suptitle(
    "Reliability diagrams - evaluation only\n"
    "Marker size reflects bin support within each curve"
)

save(fig, "fig17_lr_reliability_diagrams")

# ==================================================
# FIGURE 18 - CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(3, 2, figsize=(10, 13))

for i, horizon in enumerate(HORIZONS):

    for j, variant in enumerate(VARIANTS):

        ax = axes[i, j]
        r = metric(horizon, variant)

        matrix = np.array([
            [r["tn"], r["fp"]],
            [r["fn"], r["tp"]]
        ], dtype=int)

        normalized = (
            matrix / matrix.sum(axis=1, keepdims=True)
        )

        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for a in range(2):

            for b in range(2):

                ax.text(
                    b, a,
                    f"{matrix[a,b]}\n{normalized[a,b]:.1%}",
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                    color=(
                        "white"
                        if normalized[a,b] > 0.55
                        else "black"
                    )
                )

        ax.set_xticks([0, 1], ["Negative", "Positive"])
        ax.set_yticks([0, 1], ["Negative", "Positive"])
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Actual target")
        ax.set_title(
            f"{horizon}s - {variant} - F1={r['f1']:.3f}"
        )

fig.suptitle(
    "Confusion matrices - calibrated decisions"
)

save(fig, "fig18_lr_confusion_matrices")

# ==================================================
# FIGURE 19 - THRESHOLD OPTIMIZATION
# Calibration data, NOT evaluation data
# ==================================================

fig, axes = plt.subplots(3, 2, figsize=(12, 13))

for i, horizon in enumerate(HORIZONS):

    for j, variant in enumerate(VARIANTS):

        ax = axes[i, j]

        frame = thresholds[
            thresholds["horizon_seconds"].eq(horizon)
            & thresholds["variant"].eq(variant)
        ].sort_values("threshold")

        selected = frame[
            frame["selected"].eq(True)
        ]

        assert len(selected) == 1

        threshold = selected["threshold"].iloc[0]

        for col, color in [
            ("precision", "#28658C"),
            ("recall", "#D97706"),
            ("f2", "#8055A5")
        ]:

            ax.plot(
                frame["threshold"],
                frame[col],
                color=color,
                label=col.upper()
            )

        ax.axvline(
            threshold,
            color="black",
            linestyle="--",
            label=f"Threshold={threshold:.3f}"
        )

        ax.set_title(f"{horizon}s - {variant}")
        ax.set_xlabel("Decision threshold")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)

fig.suptitle(
    "F2 threshold optimization - calibration subset"
)

save(fig, "fig19_lr_threshold_optimization")

# ==================================================
# FIGURE 20 - SIGNED NUMERIC COEFFICIENTS
# ==================================================

fig, axes = plt.subplots(3, 2, figsize=(16, 15))

for i, horizon in enumerate(HORIZONS):

    for j, variant in enumerate(VARIANTS):

        ax = axes[i, j]

        frame = coefficients[
            coefficients["horizon_seconds"].eq(horizon)
            & coefficients["variant"].eq(variant)
            & coefficients["feature"].str.startswith("numeric__")
        ].nlargest(
            10, "absolute_coefficient"
        ).sort_values("coefficient")

        names = frame["feature"].str.replace(
            "numeric__", "", regex=False
        )

        ax.barh(
            names,
            frame["coefficient"],
            color=[
                "#8055A5" if v >= 0 else "#28658C"
                for v in frame["coefficient"]
            ]
        )

        ax.axvline(0, color="black", linewidth=1)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("Signed standardized coefficient")
        ax.set_title(f"{horizon}s - {variant}")

fig.suptitle(
    "Logistic Regression: top numeric coefficients\n"
    "Descriptive interpretation, not causal importance"
)

save(fig, "fig20_lr_signed_coefficients")

# ==================================================
# FIGURE 21 - ANTICIPATION DELAYS
# ==================================================

fig, axes = plt.subplots(1, 3, figsize=(13, 5.5))

for ax, horizon in zip(axes, HORIZONS):

    values = []

    for variant in VARIANTS:

        frame = events[
            events["horizon_seconds"].eq(horizon)
            & events["variant"].eq(variant)
        ]

        values.append(
            frame["anticipation_seconds"].dropna().to_numpy()
        )

    bp = ax.boxplot(
        values,
        patch_artist=True,
        showmeans=True
    )

    for patch, variant in zip(
        bp["boxes"], VARIANTS
    ):

        patch.set_facecolor(COLORS[variant])
        patch.set_alpha(0.5)

    rng = np.random.default_rng(42)

    for i, array in enumerate(values):

        ax.scatter(
            i+1+rng.uniform(-0.07, 0.07, len(array)),
            array,
            s=25,
            color=COLORS[VARIANTS[i]],
            alpha=0.8
        )

    ax.set_xticks([1, 2], ["Standard", "Balanced"])
    ax.set_ylim(0, horizon*1.08)
    ax.set_ylabel("Anticipation (seconds)")
    ax.set_title(f"Horizon {horizon}s")
    ax.grid(axis="y", alpha=0.15)

fig.suptitle(
    "Lead-time distributions - anticipated eligible onsets only"
)

save(fig, "fig21_lr_anticipation_boxplots")

# ==================================================
# FIGURE 22 - REAL TEMPORAL EXAMPLES
# Deterministic selection independent of detection success
# ==================================================

fig, axes = plt.subplots(3, 1, figsize=(13, 11))

temporal_examples = []

for ax, horizon in zip(axes, HORIZONS):

    candidates = events[
        events["horizon_seconds"].eq(horizon)
        & events["variant"].eq("standard")
        & events["scenario"].isin(["S03", "S04", "S05"])
    ].sort_values(
        ["run_id", "service", "future_onset_epoch"]
    )

    event = candidates.iloc[0]

    onset = int(event["future_onset_epoch"])

    temporal_examples.append({
        "horizon_seconds": horizon,
        "run_id": event["run_id"],
        "scenario": event["scenario"],
        "service": event["service"],
        "onset_epoch": onset
    })

    for variant in VARIANTS:

        frame = pred[
            pred["horizon_seconds"].eq(horizon)
            & pred["variant"].eq(variant)
            & pred["run_id"].eq(event["run_id"])
            & pred["service"].eq(event["service"])
        ].sort_values("epoch").copy()

        frame["relative_time"] = frame["epoch"] - onset

        frame = frame[
            frame["relative_time"].between(
                -horizon-60, 60
            )
        ]

        threshold = frame[
            "decision_threshold"
        ].dropna()

        assert not threshold.empty

        ax.plot(
            frame["relative_time"],
            frame["calibrated_probability"],
            color=COLORS[variant],
            linewidth=1.8,
            marker=".",
            label=variant
        )

        ax.axhline(
            threshold.iloc[0],
            color=COLORS[variant],
            linestyle="--",
            alpha=0.7
        )

    ax.axvline(
        0,
        color="#DC2626",
        linestyle=":",
        linewidth=2,
        label="Critical onset"
    )

    ax.axvspan(
        -horizon, 0,
        color="#16A34A",
        alpha=0.06
    )

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Seconds relative to critical onset")
    ax.set_ylabel("Calibrated probability")

    ax.set_title(
        f"{horizon}s | {event['run_id']} | "
        f"{event['service']}"
    )

    ax.legend(fontsize=9)
    ax.grid(alpha=0.15)

fig.suptitle(
    "Real prediction trajectories - reserved evaluation runs\n"
    "Gaps indicate prediction abstention"
)

save(fig, "fig22_lr_temporal_prediction_examples")

# ==================================================
# FIGURE 23 - NORMAL SCENARIO FALSE POSITIVES
# ==================================================

normal = metrics[
    metrics["scope"].eq("scenario")
    & metrics["group"].eq("S01")
    & metrics["decision_mode"].eq("calibrated")
].copy()

assert len(normal) == 4
assert normal["positive"].eq(0).all()

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(2)

for i, variant in enumerate(VARIANTS):

    frame = normal[
        normal["variant"].eq(variant)
    ].set_index(
        "horizon_seconds"
    ).reindex([60, 180])

    bars = ax.bar(
        x+(i-0.5)*0.35,
        frame["false_positive_rate"],
        width=0.35,
        color=COLORS[variant],
        label=variant
    )

    ax.bar_label(
        bars,
        labels=[
            f"{int(r.fp)}/{int(r.rows)}\n"
            f"{r.false_positive_rate:.1%}"
            for r in frame.itertuples()
        ],
        padding=3
    )

ax.set_xticks(x, ["1 min", "3 min"])
ax.set_ylim(0, 0.24)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylabel("False positive rate")
ax.set_title(
    "Normal operation S01 - evaluation\n"
    "No eligible 300s targets"
)
ax.legend()
ax.grid(axis="y", alpha=0.15)

save(fig, "fig23_lr_normal_false_positives")

# ==================================================
# FIGURE 24 - BRIER BEFORE AND AFTER
# ==================================================

fig, ax = plt.subplots(figsize=(11, 6))

labels = []
before = []
after = []

for horizon in HORIZONS:

    for variant in VARIANTS:

        frame = global_metrics[
            global_metrics["horizon_seconds"].eq(horizon)
            & global_metrics["variant"].eq(variant)
        ].set_index("decision_mode")

        labels.append(
            f"{horizon}s\n{variant}"
        )

        before.append(
            frame.loc["raw_05", "brier_score"]
        )

        after.append(
            frame.loc["calibrated", "brier_score"]
        )

x = np.arange(6)

for i, (name, values, color) in enumerate([
    ("Before", before, "#D97706"),
    ("After", after, "#8055A5")
]):

    bars = ax.bar(
        x+(i-0.5)*0.35,
        values,
        width=0.35,
        label=name,
        color=color
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.3f}" for v in values],
        padding=3,
        fontsize=9
    )

ax.set_xticks(x, labels)
ax.set_ylim(0, max(before+after)*1.2)
ax.set_ylabel("Brier score - lower is better")
ax.set_title(
    "Probability calibration on reserved evaluation runs"
)
ax.legend()
ax.grid(axis="y", alpha=0.15)

save(fig, "fig24_lr_brier_comparison")

# ==================================================
# REPORT TABLES AND FIGURE INDEX
# ==================================================

comparison_rows = []

for horizon in HORIZONS:

    standard = metric(horizon, "standard")
    balanced = metric(horizon, "balanced")

    comparison_rows.append({
        "horizon_seconds": horizon,
        "standard_f2": standard["f2"],
        "balanced_f2": balanced["f2"],
        "standard_ap": standard["average_precision"],
        "balanced_ap": balanced["average_precision"],
        "standard_brier": standard["brier_score"],
        "balanced_brier": balanced["brier_score"],
        "provisional_variant": (
            "standard"
            if standard["f2"] >= balanced["f2"]
            else "balanced"
        )
    })

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    OUT / "provisional_lr_variant_comparison.csv",
    index=False
)

normal.to_csv(
    OUT / "normal_scenario_false_positive_report.csv",
    index=False
)

pd.DataFrame(temporal_examples).to_csv(
    OUT / "temporal_example_manifest.csv",
    index=False
)

# Preserve all coefficients, including service categories.

coefficients[
    coefficients["feature"].str.startswith("categorical__")
].to_csv(
    OUT / "service_category_coefficients.csv",
    index=False
)

# ==================================================
# REPORT-READY SCIENTIFIC DISCUSSION
# ==================================================

lines = [
    "# K09 - Scientific visualization and discussion",
    "",
    "## Evaluation protocol",
    "",
    "- Twelve reserved evaluation experiments.",
    "- Calibration and evaluation runs are disjoint.",
    "- Six Logistic Regression models.",
    "- Test partition not accessed.",
    "",
    "## Comparative results",
    "",
    "| Horizon | Standard F2 | Balanced F2 | Standard AP | Balanced AP | Provisional choice |",
    "|---|---:|---:|---:|---:|---|"
]

for r in comparison.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.standard_f2:.4f} | "
        f"{r.balanced_f2:.4f} | "
        f"{r.standard_ap:.4f} | "
        f"{r.balanced_ap:.4f} | "
        f"{r.provisional_variant} |"
    )

lines.extend([
    "",
    "## Interpretation",
    "",
    "- Standard has the highest F2 at all horizons.",
    "- Balanced anticipates all 22 eligible 60s onsets.",
    "- Standard generates fewer false positives in S01.",
    "- Calibration improves Brier for all balanced models.",
    "- Standard Brier slightly worsens at 60s and 180s.",
    "- Variant selection is provisional.",
    "",
    "## Limitations",
    "",
    "- Temporal observations are correlated.",
    "- Five-minute labels exclude S01, S02 and S06.",
    "- False positive counts refer to observation-level decisions.",
    "- Eligible onsets are not all critical episodes.",
    "- Mean lead time includes anticipated onsets only.",
    "- Signed coefficients are not causal effects.",
    "- Separate horizon probabilities are not constrained",
    "  to be monotonically increasing.",
    "- Final generalization must be assessed on Test.",
    "",
    "## Figures",
    ""
])

for name in generated:

    lines.append(
        f"- results/figures/k09/{name}.png"
    )

doc = Path("docs/k09_lr_scientific_discussion.md")

doc.write_text(
    "\n".join(lines)+"\n",
    encoding="utf-8"
)

# ==================================================
# FINAL VALIDATION
# ==================================================

assert len(generated) == 10

for name in generated:

    for ext in ["png", "svg"]:

        assert (FIG / f"{name}.{ext}").is_file()

png = sorted(FIG.glob("fig*.png"))
svg = sorted(FIG.glob("fig*.svg"))

assert {p.stem for p in png} == {
    p.stem for p in svg
}

result = {
    "status": "passed",
    "new_figures": generated,
    "new_figure_count": len(generated),
    "total_k09_figures": len(png),
    "total_k09_image_files": len(png)+len(svg),
    "temporal_examples": temporal_examples,
    "temporal_selection": "first eligible progressive onset by sorted keys",
    "models_refitted": False,
    "thresholds_modified": False,
    "test_accessed": False,
    "report": str(doc)
}

with open(
    FIG / "lr_visualization_manifest.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(result, f, indent=2)

print("\n=== PROVISIONAL LR COMPARISON ===")
print(comparison.round(5).to_string(index=False))

print("\n=== FINAL SCIENTIFIC VISUALIZATION SUMMARY ===")
print("New figures:", len(generated))
print("Total K09 figures:", len(png))
print("Total K09 image files:", len(png)+len(svg))
print("Models refitted: False")
print("Thresholds modified: False")
print("Test accessed: False")
print("Report:", doc)

print("\nK09 LR SCIENTIFIC VISUALIZATION: PASS")
