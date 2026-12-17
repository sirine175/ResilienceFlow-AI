from pathlib import Path
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("data/processed/banking")
OUT = Path("results/validation/prediction_readiness")
FIG = Path("results/figures/k09")
DOCS = Path("docs")

for folder in [OUT, FIG, DOCS]:
    folder.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]
HORIZONS = [60, 180, 300]

MIN_COMPLETENESS = 0.80
MIN_UNIQUE = 2
MIN_CORRELATION_ROWS = 30

STATS = [
    "mean", "std", "min", "max",
    "delta", "slope", "coverage"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

print("=== SUPERVISED FEATURE SELECTION ===")

# ==================================================
# 1. VERIFY PREVIOUS AUDIT
# ==================================================

with open(
    OUT / "prediction_dataset_audit.json",
    encoding="utf-8"
) as f:
    audit = json.load(f)

if audit["status"] != "passed":

    print("Previous dataset audit requires review.")
    print(json.dumps(audit, indent=2))

    raise SystemExit(
        "Resolve prediction label audit before training."
    )

assert audit["test_accessed"] is False
assert audit["feature_target_alignment"] is True
assert audit["partition_isolation"] is True

# ==================================================
# 2. LOAD TRAIN ONLY
# ==================================================

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

Y = pd.read_parquet(
    BASE / "prediction_labels_operational_train.parquet"
)

assert len(X) == len(Y) == 27234
assert X["run_id"].nunique() == 72

assert not X.duplicated(KEYS).any()
assert not Y.duplicated(KEYS).any()

TARGETS = [
    f"critical_next_{h}s"
    for h in HORIZONS
]

data = X.merge(
    Y[KEYS + TARGETS],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(columns="_merge")

# ==================================================
# 3. BUILD EXPLICIT FEATURE ALLOWLIST
# ==================================================

suffix = "_60s_coverage"

metric_roots = sorted([
    c[:-len(suffix)]
    for c in X.columns
    if c.endswith(suffix)
])

assert len(metric_roots) == 7
assert all(root in X.columns for root in metric_roots)

transaction_roots = [
    root for root in metric_roots
    if root.startswith("transaction_throughput")
]

assert len(transaction_roots) == 1

allowed_roots = [
    root for root in metric_roots
    if root not in transaction_roots
]

candidates = []
structural_exclusions = []

for root in metric_roots:

    family = [root, f"{root}_missing"]

    for window in [60, 180]:

        family.extend([
            f"{root}_{window}s_{stat}"
            for stat in STATS
        ])

    existing = [
        c for c in family
        if c in X.columns
    ]

    if root in transaction_roots:
        structural_exclusions.extend(existing)
    else:
        candidates.extend(existing)

candidates = sorted(set(candidates))

assert candidates
assert not set(KEYS).intersection(candidates)
assert not set(TARGETS).intersection(candidates)

assert all(
    pd.api.types.is_numeric_dtype(X[c])
    or pd.api.types.is_bool_dtype(X[c])
    for c in candidates
)

print("\nMetric families:")
print(metric_roots)

print("\nCandidate metric families:")
print(allowed_roots)

print("Numeric candidates:", len(candidates))

print(
    "Excluded transaction features:",
    len(structural_exclusions)
)

print("Categorical feature: service")

# ==================================================
# 4. PREPARE REPORTS
# ==================================================

selection_rows = []
association_rows = []
correlation_rows = []
generated = []

manifest = {
    "status": "pending",
    "partition": "train",
    "protocol": "operational_prediction_v1",
    "minimum_completeness": MIN_COMPLETENESS,
    "minimum_unique_values": MIN_UNIQUE,
    "categorical_features": ["service"],
    "numeric_candidates": candidates,
    "structural_exclusions": structural_exclusions,
    "validation_accessed": False,
    "test_accessed": False,
    "model_trained": False,
    "horizons": {}
}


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
# 5. SELECT FEATURES PER HORIZON
# ==================================================

for index, horizon in enumerate(HORIZONS):

    print(f"\n{'='*60}")
    print(f"HORIZON: {horizon}s")
    print("="*60)

    target = f"critical_next_{horizon}s"

    frame = data.loc[
        data[target].notna()
    ].copy()

    y = frame[target].astype(int)

    assert set(y.unique()) == {0, 1}

    positive = int(y.eq(1).sum())
    negative = int(y.eq(0).sum())

    selected = []
    excluded = []

    for feature in candidates:

        values = frame[feature].astype(float)

        completeness = float(
            values.notna().mean()
        )

        unique = int(
            values.nunique(dropna=True)
        )

        infinite = int(
            np.isinf(values.to_numpy()).sum()
        )

        assert infinite == 0, (
            f"Infinite values in {feature}"
        )

        if completeness < MIN_COMPLETENESS:

            keep = False
            reason = "insufficient_completeness"

        elif unique < MIN_UNIQUE:

            keep = False
            reason = "constant_or_empty"

        else:

            keep = True
            reason = "selected"

        selection_rows.append({
            "horizon_seconds": horizon,
            "feature": feature,
            "rows": len(frame),
            "completeness": completeness,
            "missing": int(values.isna().sum()),
            "unique_values": unique,
            "selected": keep,
            "reason": reason
        })

        if keep:
            selected.append(feature)
        else:
            excluded.append(feature)

    assert selected

    numeric = frame[selected].astype(float)

    assert not np.isinf(
        numeric.to_numpy()
    ).any()

    # ==================================================
    # 6. FEATURE-TARGET ASSOCIATION
    # ==================================================

    associations = []

    for feature in selected:

        valid = numeric[feature].notna()

        x_feature = numeric.loc[
            valid, feature
        ]

        y_feature = y.loc[valid]

        rho = np.nan

        if (
            len(x_feature) >= MIN_CORRELATION_ROWS
            and x_feature.nunique() >= 2
            and y_feature.nunique() == 2
        ):

            rho = float(
                x_feature.corr(
                    y_feature,
                    method="spearman"
                )
            )

        row = {
            "horizon_seconds": horizon,
            "feature": feature,
            "spearman_target": rho,
            "absolute_spearman": abs(rho),
            "observations": int(valid.sum()),
            "positive_observations": int(
                y_feature.eq(1).sum()
            )
        }

        associations.append(row)
        association_rows.append(row)

    ranking = pd.DataFrame(
        associations
    ).sort_values(
        ["absolute_spearman", "feature"],
        ascending=[False, True]
    )

    ranking.to_csv(
        OUT / f"feature_target_association_{horizon}s.csv",
        index=False
    )

    # ==================================================
    # 7. FEATURE CORRELATION MATRIX
    # ==================================================

    correlation = numeric.corr(
        method="spearman",
        min_periods=MIN_CORRELATION_ROWS
    )

    correlation.to_csv(
        OUT / f"feature_correlation_{horizon}s.csv"
    )

    strong_count = 0

    for i, first in enumerate(selected):

        for j in range(i+1, len(selected)):

            second = selected[j]
            rho = correlation.iloc[i, j]

            if pd.notna(rho) and abs(rho) >= 0.90:

                strong_count += 1

                correlation_rows.append({
                    "horizon_seconds": horizon,
                    "feature_1": first,
                    "feature_2": second,
                    "spearman": float(rho)
                })

    # ==================================================
    # 8. REPORT FIGURE - CORRELATION HEATMAP
    # ==================================================

    top_features = ranking.dropna(
        subset=["absolute_spearman"]
    ).head(20)["feature"].tolist()

    assert top_features

    matrix = correlation.loc[
        top_features, top_features
    ]

    fig, ax = plt.subplots(figsize=(13, 11))

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#D1D5DB")

    im = ax.imshow(
        matrix.to_numpy(),
        cmap=cmap,
        vmin=-1,
        vmax=1
    )

    positions = np.arange(len(top_features))

    ax.set_xticks(
        positions,
        top_features,
        rotation=90,
        fontsize=8
    )

    ax.set_yticks(
        positions,
        top_features,
        fontsize=8
    )

    ax.set_title(
        f"Spearman correlation - horizon {horizon}s\n"
        f"Top 20 descriptive associations - Train"
    )

    cb = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.03
    )

    cb.set_label("Spearman correlation")

    save(
        fig,
        f"fig{6+index:02d}_feature_correlation_{horizon}s"
    )

    # ==================================================
    # 9. REPORT FIGURE - TARGET ASSOCIATION
    # ==================================================

    top = ranking.dropna(
        subset=["spearman_target"]
    ).head(15).sort_values(
        "absolute_spearman"
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    colors = [
        "#8055A5" if v >= 0 else "#28658C"
        for v in top["spearman_target"]
    ]

    bars = ax.barh(
        top["feature"],
        top["spearman_target"],
        color=colors
    )

    ax.axvline(
        0, color="#333333",
        linewidth=1
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.3f}"
            for v in top["spearman_target"]
        ],
        padding=4,
        fontsize=9
    )

    ax.set_xlim(-1.1, 1.1)
    ax.set_xlabel("Spearman association with target")

    ax.set_title(
        f"Feature-target associations - {horizon}s\n"
        f"Train only | descriptive analysis"
    )

    ax.grid(axis="x", alpha=0.15)

    save(
        fig,
        f"fig{9+index:02d}_target_association_{horizon}s"
    )

    # ==================================================
    # 10. HORIZON MANIFEST
    # ==================================================

    manifest["horizons"][str(horizon)] = {
        "target": target,
        "training_rows": len(frame),
        "training_runs": int(
            frame["run_id"].nunique()
        ),
        "positive": positive,
        "negative": negative,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "selected_features": selected,
        "excluded_features": excluded,
        "strong_correlation_pairs": strong_count,
        "categorical_features": ["service"],
        "top_descriptive_features": top_features
    }

    print("Training rows:", len(frame))
    print("Positive rows:", positive)
    print("Negative rows:", negative)
    print("Selected numeric features:", len(selected))
    print("Excluded numeric features:", len(excluded))
    print("Strong correlation pairs:", strong_count)

    print("\nTop 10 feature-target associations:")

    print(
        ranking[
            [
                "feature",
                "spearman_target",
                "observations"
            ]
        ].head(10).round(4).to_string(index=False)
    )

# ==================================================
# 11. EXPORT SCIENTIFIC TABLES
# ==================================================

selection = pd.DataFrame(selection_rows)

selection.to_csv(
    OUT / "supervised_feature_selection.csv",
    index=False
)

pd.DataFrame(association_rows).to_csv(
    OUT / "supervised_feature_associations.csv",
    index=False
)

pd.DataFrame(
    correlation_rows,
    columns=[
        "horizon_seconds",
        "feature_1",
        "feature_2",
        "spearman"
    ]
).to_csv(
    OUT / "supervised_strong_correlations.csv",
    index=False
)

# ==================================================
# 12. GLOBAL SUMMARY
# ==================================================

summary_rows = []

for horizon, info in manifest["horizons"].items():

    summary_rows.append({
        "horizon_seconds": int(horizon),
        "training_rows": info["training_rows"],
        "positive": info["positive"],
        "negative": info["negative"],
        "candidates": info["candidate_count"],
        "selected": info["selected_count"],
        "excluded": info["excluded_count"],
        "strong_pairs": info["strong_correlation_pairs"]
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "supervised_feature_summary.csv",
    index=False
)

assert len(generated) == 6
assert len(summary) == 3

manifest["status"] = "passed"
manifest["figures"] = generated
manifest["figure_count"] = len(generated)
manifest["correlation_based_removal"] = False

with open(
    OUT / "supervised_feature_manifest.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(manifest, f, indent=2)

# ==================================================
# 13. REPORT DOCUMENTATION
# ==================================================

lines = [
    "# K09 - Supervised feature selection",
    "",
    "## Methodology",
    "",
    "- Train partition only.",
    "- Independent feature selection for each horizon.",
    "- Minimum completeness: 80%.",
    "- Constant features removed.",
    "- Current and historical metrics only.",
    "- Service retained as a categorical variable.",
    "- Transaction throughput excluded from the pooled baseline.",
    "- Scenario, phase, injection and identifiers excluded.",
    "- Spearman association is descriptive, not causal.",
    "- Strongly correlated features are not removed automatically.",
    "",
    "## Results",
    "",
    "| Horizon | Training rows | Candidates | Selected | Strong pairs |",
    "|---|---:|---:|---:|---:|"
]

for r in summary.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.training_rows} | "
        f"{r.candidates} | "
        f"{r.selected} | "
        f"{r.strong_pairs} |"
    )

lines.extend([
    "",
    "## Interpretation limitations",
    "",
    "- Pooled correlations can reflect service differences.",
    "- Temporal samples are not independent.",
    "- Association does not establish predictive importance.",
    "- Multicollinearity may affect coefficient interpretation.",
    "- No supervised model has been trained yet.",
    "- Five-minute targets cover progressive scenarios only.",
    "- Test remains locked.",
    "",
    "## Figures",
    ""
])

for name in generated:
    lines.append(
        f"- results/figures/k09/{name}.png"
    )

report_path = DOCS / "k09_supervised_feature_selection.md"

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("\n=== FINAL FEATURE SELECTION SUMMARY ===")

print(summary.to_string(index=False))

print("\nNew scientific figures:", len(generated))
print("New image files:", len(generated)*2)

print("Report:", report_path)

print("Validation accessed: False")
print("Test accessed: False")
print("Model trained: False")

print("\nSUPERVISED FEATURE SELECTION: PASS")
