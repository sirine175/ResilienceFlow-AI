from pathlib import Path
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE = Path("data/processed/banking")
OUT = Path("results/validation/prediction_readiness")
FIG = Path("results/figures/k09")
DOCS = Path("docs")

for folder in [OUT, FIG, DOCS]:
    folder.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

HORIZONS = [60, 180, 300]

TARGETS = [
    f"critical_next_{h}s"
    for h in HORIZONS
]

CRITERIA = [
    "cpu_threshold_hit",
    "memory_threshold_hit",
    "latency_threshold_hit",
    "errors_threshold_hit"
]

SCENARIOS = [
    "S01", "S02", "S03",
    "S04", "S05", "S06"
]

COLORS = {
    "positive": "#8055A5",
    "negative": "#28658C",
    "unknown": "#CBD5E1"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "legend.frameon": False
})

audit_rows = []
distribution_rows = []
transition_rows = []
eligibility_rows = []
reason_rows = []
generated = []
run_sets = {}

print("=== OPERATIONAL PREDICTION SCIENTIFIC AUDIT ===")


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


# ==================================================
# 1. AUDIT BOTH DEVELOPMENT PARTITIONS
# ==================================================

for split in ["train", "validation"]:

    print(f"\n=== PARTITION: {split.upper()} ===")

    X = pd.read_parquet(
        BASE / f"features_{split}.parquet"
    )

    old = pd.read_parquet(
        BASE / f"prediction_labels_{split}.parquet"
    )

    new = pd.read_parquet(
        BASE /
        f"prediction_labels_operational_{split}.parquet"
    )

    states = pd.read_parquet(
        BASE / f"critical_states_{split}.parquet"
    )

    expected_rows = (
        27234 if split == "train" else 9072
    )

    expected_runs = (
        72 if split == "train" else 24
    )

    for frame in [X, old, new, states]:
        assert not frame.duplicated(KEYS).any()

    assert len(X) == len(old) == len(new) == expected_rows

    run_sets[split] = set(X["run_id"])

    assert len(run_sets[split]) == expected_runs

    # Exact alignment between features and targets

    canonical = X[KEYS].sort_values(
        KEYS
    ).reset_index(drop=True)

    for frame in [old, new]:

        pd.testing.assert_frame_equal(
            canonical,
            frame[KEYS].sort_values(
                KEYS
            ).reset_index(drop=True)
        )

    data = new.merge(
        states[KEYS + CRITERIA],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert data["_merge"].eq("both").all()

    data = data.drop(columns="_merge")

    renamed = old[
        KEYS + TARGETS
    ].rename(
        columns={
            c: f"conditional_{c}"
            for c in TARGETS
        }
    )

    data = data.merge(
        renamed,
        on=KEYS,
        validate="one_to_one"
    )

    assert len(data) == expected_rows

    # ==================================================
    # 2. CURRENT STATE ELIGIBILITY
    # ==================================================

    for col in CRITERIA:
        assert data[col].dropna().isin([0, 1]).all()

    current_safe = (
        data[CRITERIA]
        .eq(0)
        .fillna(False)
        .all(axis=1)
    )

    current_hit = (
        data[CRITERIA]
        .eq(1)
        .fillna(False)
        .any(axis=1)
    )

    assert np.array_equal(
        current_safe.to_numpy(),
        data["current_state_eligible"].to_numpy()
    )

    data["eligibility_status"] = np.select(
        [
            current_safe.to_numpy(dtype=bool),
            current_hit.to_numpy(dtype=bool)
        ],
        [
            "eligible",
            "known_threshold_hit"
        ],
        default="unknown_current_criteria"
    )

    print("\n--- CURRENT STATE ELIGIBILITY ---")

    print(
        data["eligibility_status"]
        .value_counts().to_string()
    )

    for keys, frame in data.groupby(
        ["scenario", "phase", "eligibility_status"]
    ):

        eligibility_rows.append({
            "partition": split,
            "scenario": keys[0],
            "phase": keys[1],
            "status": keys[2],
            "rows": len(frame)
        })

    # Verify future observation availability

    last_epoch = data.groupby(
        ["run_id", "service"]
    )["epoch"].transform("max")

    remaining_seconds = (
        last_epoch - data["epoch"]
    )

    # ==================================================
    # 3. TARGET AND TRANSITION AUDIT
    # ==================================================

    for horizon in HORIZONS:

        target = f"critical_next_{horizon}s"
        old_target = f"conditional_{target}"
        reason_col = f"label_reason_{horizon}s"

        y = data[target]
        previous = data[old_target]

        assert y.dropna().isin([0, 1]).all()
        assert previous.dropna().isin([0, 1]).all()

        known = y.notna()

        assert current_safe.loc[known].all()

        assert remaining_seconds.loc[known].ge(
            horizon + 20
        ).all()

        assert data.loc[
            y.eq(1), reason_col
        ].eq("confirmed_future_event").all()

        assert data.loc[
            y.eq(0), reason_col
        ].eq("no_possible_future_event").all()

        positives = int(y.eq(1).sum())
        negatives = int(y.eq(0).sum())
        unknown = int(y.isna().sum())
        usable = positives + negatives

        assert usable + unknown == len(data)
        assert positives > 0
        assert negatives > 0

        both_known = previous.notna() & y.notna()

        contradictions = int(
            (
                both_known
                & previous.ne(y)
            ).sum()
        )

        newly_labelled = int(
            (
                previous.isna()
                & y.notna()
            ).sum()
        )

        lost_labels = int(
            (
                previous.notna()
                & y.isna()
            ).sum()
        )

        audit_rows.append({
            "partition": split,
            "horizon_seconds": horizon,
            "rows": len(data),
            "positive": positives,
            "negative": negatives,
            "unknown": unknown,
            "usable": usable,
            "coverage": usable / len(data),
            "positive_rate": positives / usable,
            "negative_positive_ratio": (
                negatives / positives
            ),
            "majority_accuracy": (
                max(positives, negatives) / usable
            ),
            "positive_runs": int(
                data.loc[y.eq(1), "run_id"].nunique()
            ),
            "both_protocols_known": int(both_known.sum()),
            "newly_labelled": newly_labelled,
            "lost_labels": lost_labels,
            "contradictions": contradictions
        })

        print(f"\n--- HORIZON {horizon}s ---")
        print("Usable:", usable)
        print("Positive rate:", round(100*positives/usable, 3))
        print("Newly labelled:", newly_labelled)
        print("Lost labels:", lost_labels)
        print("Contradictions:", contradictions)

        # Old / new label transition matrix

        old_text = previous.map({
            0: "negative", 1: "positive"
        }).fillna("unknown")

        new_text = y.map({
            0: "negative", 1: "positive"
        }).fillna("unknown")

        transitions = pd.crosstab(
            old_text, new_text
        )

        print("\nLabel transitions:")
        print(transitions.to_string())

        for old_label in transitions.index:

            for new_label in transitions.columns:

                transition_rows.append({
                    "partition": split,
                    "horizon_seconds": horizon,
                    "conditional_label": old_label,
                    "operational_label": new_label,
                    "rows": int(
                        transitions.loc[old_label, new_label]
                    )
                })

        # Label reasons

        for reason, count in data[
            reason_col
        ].value_counts().items():

            reason_rows.append({
                "partition": split,
                "horizon_seconds": horizon,
                "reason": reason,
                "rows": int(count)
            })

        # Detailed distributions

        for dimension in [
            "scenario", "phase", "service"
        ]:

            for group, frame in data.groupby(dimension):

                values = frame[target]

                p = int(values.eq(1).sum())
                n = int(values.eq(0).sum())
                u = int(values.isna().sum())

                distribution_rows.append({
                    "partition": split,
                    "horizon_seconds": horizon,
                    "dimension": dimension,
                    "group": group,
                    "rows": len(frame),
                    "positive": p,
                    "negative": n,
                    "unknown": u,
                    "usable": p+n,
                    "coverage": (p+n)/len(frame)
                })

    # Check cumulative horizon consistency

    for short, long in [
        (60, 180),
        (180, 300),
        (60, 300)
    ]:

        a = data[f"critical_next_{short}s"]
        b = data[f"critical_next_{long}s"]

        contradiction = a.eq(1) & b.eq(0)

        assert not contradiction.any()

# ==================================================
# 4. EXPORT SCIENTIFIC AUDIT
# ==================================================

assert not (
    run_sets["train"] & run_sets["validation"]
)

audit = pd.DataFrame(audit_rows)
distribution = pd.DataFrame(distribution_rows)
eligibility = pd.DataFrame(eligibility_rows)
transitions = pd.DataFrame(transition_rows)
reasons = pd.DataFrame(reason_rows)

tables = {
    "prediction_target_audit.csv": audit,
    "prediction_label_transitions.csv": transitions,
    "prediction_detailed_distribution.csv": distribution,
    "prediction_eligibility_diagnostic.csv": eligibility,
    "prediction_label_reasons.csv": reasons
}

for name, table in tables.items():
    table.to_csv(OUT / name, index=False)

# ==================================================
# FIGURE 1 - PROTOCOL COMPARISON
# ==================================================

comparison = pd.read_csv(
    OUT / "prediction_protocol_comparison.csv"
)

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5.5)
)

x = np.arange(3)

for ax, split in zip(
    axes, ["train", "validation"]
):

    frame = comparison[
        comparison["partition"].eq(split)
    ]

    for i, version in enumerate(
        ["conditional", "operational"]
    ):

        values = frame[
            frame["version"].eq(version)
        ].set_index(
            "horizon_seconds"
        ).reindex(HORIZONS)["usable"]

        bars = ax.bar(
            x + (i-0.5)*0.35,
            values,
            width=0.35,
            label=version.capitalize(),
            color=["#64748B", "#8055A5"][i]
        )

        ax.bar_label(
            bars, padding=3, fontsize=9
        )

    ax.set_xticks(
        x, ["1 min", "3 min", "5 min"]
    )

    ax.set_title(split.capitalize())
    ax.set_ylabel("Usable observations")
    ax.set_ylim(0, ax.get_ylim()[1]*1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.15)

fig.suptitle(
    "Conditional vs operational prediction targets"
)

save(fig, "fig01_prediction_protocol_comparison")

# ==================================================
# FIGURES 2 AND 3 - LABEL DISTRIBUTIONS
# ==================================================

for number, split in enumerate(
    ["train", "validation"], start=2
):

    frame = audit[
        audit["partition"].eq(split)
    ].set_index(
        "horizon_seconds"
    ).reindex(HORIZONS)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bottom = np.zeros(3)

    for label in [
        "negative", "positive", "unknown"
    ]:

        values = (
            frame[label] / frame["rows"]
        ).to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            color=COLORS[label],
            label=label.capitalize()
        )

        bottom += values

    ax.set_xticks(
        x, ["1 min", "3 min", "5 min"]
    )

    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.set_ylabel("Proportion of observations")
    ax.set_title(
        f"Operational label distribution - {split}"
    )
    ax.legend()

    save(
        fig,
        f"fig{number:02d}_label_distribution_{split}"
    )

# ==================================================
# FIGURE 4 - SCENARIO COVERAGE HEATMAP
# ==================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5.5)
)

for ax, split in zip(
    axes, ["train", "validation"]
):

    frame = distribution[
        distribution["partition"].eq(split)
        & distribution["dimension"].eq("scenario")
    ]

    matrix = frame.pivot(
        index="group",
        columns="horizon_seconds",
        values="coverage"
    ).reindex(
        index=SCENARIOS,
        columns=HORIZONS
    )

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    for i in range(len(SCENARIOS)):

        for j in range(len(HORIZONS)):

            value = matrix.iloc[i, j]

            ax.text(
                j, i, f"{value:.1%}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else "black"
            )

    ax.set_xticks(
        [0, 1, 2],
        ["1 min", "3 min", "5 min"]
    )

    ax.set_yticks(
        np.arange(6), SCENARIOS
    )

    ax.set_title(split.capitalize())

fig.suptitle(
    "Prediction label coverage by scenario"
)

save(fig, "fig04_scenario_coverage_heatmap")

# ==================================================
# FIGURE 5 - CLASS IMBALANCE
# ==================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

for i, split in enumerate(
    ["train", "validation"]
):

    frame = audit[
        audit["partition"].eq(split)
    ].set_index(
        "horizon_seconds"
    ).reindex(HORIZONS)

    values = frame[
        "positive_rate"
    ].to_numpy()

    bars = ax.bar(
        x + (i-0.5)*0.35,
        values,
        width=0.35,
        color=["#28658C", "#8055A5"][i],
        label=split.capitalize()
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.2%}" for v in values],
        padding=3
    )

ax.set_xticks(
    x, ["1 min", "3 min", "5 min"]
)

ax.set_ylim(0, 0.30)
ax.yaxis.set_major_formatter(
    PercentFormatter(1)
)

ax.set_ylabel("Positive class proportion")
ax.set_title("Class imbalance by prediction horizon")
ax.legend()
ax.grid(axis="y", alpha=0.15)

save(fig, "fig05_prediction_class_imbalance")

# ==================================================
# 6. REPORT-READY DOCUMENTATION
# ==================================================

lines = [
    "# K09 - Prediction Dataset Scientific Audit",
    "",
    "## Target definition",
    "",
    "A positive target indicates the onset of a",
    "confirmed critical episode within the horizon.",
    "",
    "Three consecutive hits of the same criterion",
    "are required, sampled every 10 seconds.",
    "",
    "The onset is distinct from its confirmation time.",
    "Unknown labels are not converted into negatives.",
    "",
    "## Operational target distributions",
    "",
    "| Split | Horizon | Positive | Negative | Unknown | Coverage |",
    "|---|---:|---:|---:|---:|---:|"
]

for r in audit.itertuples():

    lines.append(
        f"| {r.partition} | {r.horizon_seconds}s | "
        f"{r.positive} | {r.negative} | {r.unknown} | "
        f"{r.coverage:.2%} |"
    )

lines.extend([
    "",
    "## Label transition audit",
    "",
    "| Split | Horizon | Newly labelled | Lost labels | Contradictions |",
    "|---|---:|---:|---:|---:|"
])

for r in audit.itertuples():

    lines.append(
        f"| {r.partition} | {r.horizon_seconds}s | "
        f"{r.newly_labelled} | {r.lost_labels} | "
        f"{r.contradictions} |"
    )

lines.extend([
    "",
    "## Scientific limitations",
    "",
    "- Strong class imbalance, especially at 60 seconds.",
    "- The current state must be known and below thresholds.",
    "- Complete future horizons are required.",
    "- Short scenarios S01, S02 and S06 have no usable",
    "  300-second targets under the current protocol.",
    "- Five-minute results cannot establish performance",
    "  across all six scenarios.",
    "- Sudden injected faults are not necessarily predictable.",
    "- Scenario, phase and injection metadata are excluded",
    "  from explanatory features.",
    "- Test remains locked.",
    "",
    "## Figures",
    ""
])

for name in generated:

    lines.append(
        f"- results/figures/k09/{name}.png"
    )

report_path = DOCS / "k09_prediction_dataset_audit.md"

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

# ==================================================
# 7. FINAL VALIDATION
# ==================================================

total_contradictions = int(
    audit["contradictions"].sum()
)

total_lost_labels = int(
    audit["lost_labels"].sum()
)

needs_review = (
    total_contradictions > 0
    or total_lost_labels > 0
)

summary = {
    "status": (
        "review_required" if needs_review else "passed"
    ),
    "train_rows": 27234,
    "validation_rows": 9072,
    "partition_isolation": True,
    "feature_target_alignment": True,
    "horizon_consistency": True,
    "protocol_contradictions": total_contradictions,
    "lost_conditional_labels": total_lost_labels,
    "figure_count": len(generated),
    "figures": generated,
    "report_path": str(report_path),
    "test_accessed": False,
    "model_trained": False
}

with open(
    OUT / "prediction_dataset_audit.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

assert len(generated) == 5

print("\n=== FINAL PREDICTION DATASET AUDIT ===")

print(
    audit[
        [
            "partition",
            "horizon_seconds",
            "usable",
            "coverage",
            "positive_rate",
            "negative_positive_ratio",
            "newly_labelled",
            "lost_labels",
            "contradictions"
        ]
    ].round(4).to_string(index=False)
)

print("\nScientific figures:", len(generated))
print("Image files:", len(generated)*2)
print("Protocol contradictions:", total_contradictions)
print("Lost conditional labels:", total_lost_labels)
print("Report:", report_path)
print("Test accessed: False")
print("Model trained: False")

if needs_review:
    print("\nPREDICTION DATASET AUDIT: REVIEW REQUIRED")
else:
    print("\nPREDICTION DATASET AUDIT: PASS")
