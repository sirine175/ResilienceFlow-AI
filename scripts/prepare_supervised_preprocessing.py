from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("data/processed/banking")
READY = Path("results/validation/prediction_readiness")
OUT = Path("results/validation/logistic_regression")
MODELS = Path("models/logistic_regression/preprocessing")
FIG = Path("results/figures/k09")

for folder in [OUT, MODELS, FIG]:
    folder.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]
HORIZONS = [60, 180, 300]

SERVICES = [
    "account",
    "auth",
    "customer",
    "notification",
    "payment",
    "transfer"
]

EXPECTED = {
    60: (14718, 511, 14207, 69),
    180: (10771, 1171, 9600, 59),
    300: (7419, 1354, 6065, 52)
}

print("=== SUPERVISED PREPROCESSING ===")

# ==================================================
# 1. VERIFY FEATURE SELECTION
# ==================================================

with open(
    READY / "supervised_feature_manifest.json",
    encoding="utf-8"
) as f:
    manifest = json.load(f)

assert manifest["status"] == "passed"
assert manifest["partition"] == "train"
assert manifest["test_accessed"] is False

# ==================================================
# 2. LOAD TRAIN ONLY
# ==================================================

X = pd.read_parquet(
    BASE / "features_train.parquet"
)

Y = pd.read_parquet(
    BASE /
    "prediction_labels_operational_train.parquet"
)

assert len(X) == len(Y) == 27234
assert X["run_id"].nunique() == 72

assert not X.duplicated(KEYS).any()
assert not Y.duplicated(KEYS).any()

targets = [
    f"critical_next_{h}s"
    for h in HORIZONS
]

data = X.merge(
    Y[KEYS + targets],
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()

data = data.drop(
    columns="_merge"
).sort_values(KEYS).reset_index(drop=True)

report_rows = []
feature_rows = []
weight_rows = []
generated = []

example_distributions = {}

summary = {
    "status": "pending",
    "partition": "train",
    "protocol": "operational_prediction_v1",
    "sklearn_version": sklearn.__version__,
    "numeric_imputation": "median",
    "numeric_scaling": "StandardScaler",
    "categorical_encoding": "OneHotEncoder",
    "categorical_features": ["service"],
    "oversampling": False,
    "validation_accessed": False,
    "test_accessed": False,
    "classifier_trained": False,
    "horizons": {}
}

# ==================================================
# 3. PREPROCESS EACH PREDICTION HORIZON
# ==================================================

for horizon in HORIZONS:

    print(f"\n{'='*60}")
    print(f"HORIZON: {horizon}s")
    print("="*60)

    info = manifest["horizons"][str(horizon)]

    features = info["selected_features"]
    target = info["target"]

    frame = data.loc[
        data[target].notna()
    ].copy()

    y = frame[target].astype(int).to_numpy()

    rows, positives, negatives, n_features = (
        EXPECTED[horizon]
    )

    assert len(frame) == rows
    assert int((y == 1).sum()) == positives
    assert int((y == 0).sum()) == negatives
    assert len(features) == n_features

    assert len(features) == len(set(features))

    assert not set(features).intersection(
        KEYS + targets
    )

    assert set(frame["service"]) == set(SERVICES)

    input_features = features + ["service"]

    raw = frame[input_features].copy()

    raw[features] = raw[features].astype(float)

    numeric_raw = raw[features]

    assert not np.isinf(
        numeric_raw.to_numpy()
    ).any()

    assert numeric_raw.notna().any(axis=0).all()

    missing_before = int(
        numeric_raw.isna().sum().sum()
    )

    # ==================================================
    # 4. CREATE THE PREPROCESSING PIPELINE
    # ==================================================

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                features
            ),
            (
                "categorical",
                OneHotEncoder(
                    categories=[SERVICES],
                    handle_unknown="error"
                ),
                ["service"]
            )
        ],
        remainder="drop",
        sparse_threshold=0.0
    )

    # Fit on Train only.

    matrix = preprocessor.fit_transform(raw)

    matrix = np.asarray(matrix, dtype=float)

    expected_columns = len(features) + len(SERVICES)

    assert matrix.shape == (
        len(frame),
        expected_columns
    )

    assert np.isfinite(matrix).all()

    transformed_names = (
        preprocessor.get_feature_names_out()
        .tolist()
    )

    assert len(transformed_names) == expected_columns

    # ==================================================
    # 5. VERIFY IMPUTATION AND STANDARDIZATION
    # ==================================================

    fitted_numeric = (
        preprocessor.named_transformers_["numeric"]
    )

    imputer = fitted_numeric.named_steps["imputer"]
    scaler = fitted_numeric.named_steps["scaler"]

    imputed = imputer.transform(numeric_raw)

    expected_medians = (
        numeric_raw.median().to_numpy()
    )

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians,
        rtol=1e-10,
        atol=1e-12
    )

    original = numeric_raw.to_numpy()

    observed = ~np.isnan(original)

    np.testing.assert_allclose(
        imputed[observed],
        original[observed],
        rtol=0,
        atol=0
    )

    assert np.isfinite(imputed).all()

    scaled = scaler.transform(imputed)

    np.testing.assert_allclose(
        matrix[:, :len(features)],
        scaled,
        rtol=1e-10,
        atol=1e-12
    )

    np.testing.assert_allclose(
        scaler.mean_,
        imputed.mean(axis=0),
        rtol=1e-10,
        atol=1e-10
    )

    one_hot = matrix[:, len(features):]

    assert np.isin(one_hot, [0, 1]).all()

    np.testing.assert_allclose(
        one_hot.sum(axis=1),
        1
    )

    decoded = np.array(SERVICES)[
        one_hot.argmax(axis=1)
    ]

    assert np.array_equal(
        decoded,
        raw["service"].to_numpy()
    )

    scaled_means = scaled.mean(axis=0)
    scaled_std = scaled.std(axis=0)

    # ==================================================
    # 6. CALCULATE CLASS WEIGHTS
    # ==================================================

    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    weight_dict = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    assert np.isclose(
        weights[0] * negatives,
        weights[1] * positives
    )

    for label, count in [
        (0, negatives),
        (1, positives)
    ]:

        weight_rows.append({
            "horizon_seconds": horizon,
            "class": label,
            "observations": count,
            "class_weight": weight_dict[label],
            "weighted_observations": (
                count * weight_dict[label]
            )
        })

    # ==================================================
    # 7. COLLECT FEATURE DIAGNOSTICS
    # ==================================================

    for i, feature in enumerate(features):

        feature_rows.append({
            "horizon_seconds": horizon,
            "feature": feature,
            "missing_before": int(
                numeric_raw[feature].isna().sum()
            ),
            "missing_percent_before": float(
                numeric_raw[feature].isna().mean()*100
            ),
            "imputation_median": float(
                imputer.statistics_[i]
            ),
            "mean_before_scaling": float(
                scaler.mean_[i]
            ),
            "scale": float(
                scaler.scale_[i]
            ),
            "mean_after_scaling": float(
                scaled_means[i]
            ),
            "std_after_scaling": float(
                scaled_std[i]
            )
        })

    # Representative metrics for report figures.

    if horizon == 60:

        representative = [
            "cpu_percent",
            "memory_mb",
            "latency_p95_ms"
        ]

        for feature in representative:

            if feature not in features:
                continue

            i = features.index(feature)

            example_distributions[feature] = {
                "original": imputed[:, i].copy(),
                "scaled": scaled[:, i].copy()
            }

    # ==================================================
    # 8. SAVE PREPROCESSING ARTIFACT
    # ==================================================

    key_bytes = frame[KEYS].to_csv(
        index=False
    ).encode("utf-8")

    key_hash = hashlib.sha256(
        key_bytes
    ).hexdigest()

    artifact = {
        "horizon_seconds": horizon,
        "target": target,
        "numeric_features": features,
        "categorical_features": ["service"],
        "input_features": input_features,
        "transformed_features": transformed_names,
        "preprocessor": preprocessor,
        "class_weights": weight_dict,
        "training_rows": len(frame),
        "training_runs": int(
            frame["run_id"].nunique()
        ),
        "training_key_sha256": key_hash,
        "sklearn_version": sklearn.__version__
    }

    path = MODELS / (
        f"lr_{horizon}s_preprocessor.joblib"
    )

    joblib.dump(artifact, path)

    # ==================================================
    # 9. VERIFY RELOADED ARTIFACT
    # ==================================================

    loaded = joblib.load(path)

    restored = loaded["preprocessor"].transform(
        raw
    )

    np.testing.assert_allclose(
        matrix,
        np.asarray(restored),
        rtol=1e-10,
        atol=1e-12
    )

    assert loaded["input_features"] == input_features
    assert loaded["training_key_sha256"] == key_hash

    artifact_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    # ==================================================
    # 10. SAVE HORIZON SUMMARY
    # ==================================================

    row = {
        "horizon_seconds": horizon,
        "training_rows": len(frame),
        "positive": positives,
        "negative": negatives,
        "numeric_features": len(features),
        "one_hot_features": len(SERVICES),
        "transformed_features": matrix.shape[1],
        "missing_before": missing_before,
        "missing_after": int(
            np.isnan(matrix).sum()
        ),
        "weight_negative": weight_dict[0],
        "weight_positive": weight_dict[1],
        "artifact": str(path),
        "artifact_sha256": artifact_hash
    }

    report_rows.append(row)

    summary["horizons"][str(horizon)] = row

    print("Training rows:", len(frame))
    print("Numeric features:", len(features))
    print("One-hot features:", len(SERVICES))
    print("Transformed shape:", matrix.shape)
    print("Missing before:", missing_before)
    print("Missing after:", row["missing_after"])
    print("Negative weight:", round(weight_dict[0], 6))
    print("Positive weight:", round(weight_dict[1], 6))
    print("Serialization verified: True")

# ==================================================
# 11. EXPORT SCIENTIFIC TABLES
# ==================================================

report = pd.DataFrame(report_rows)
details = pd.DataFrame(feature_rows)
class_weights = pd.DataFrame(weight_rows)

report.to_csv(
    OUT / "preprocessing_report.csv",
    index=False
)

details.to_csv(
    OUT / "preprocessing_feature_statistics.csv",
    index=False
)

class_weights.to_csv(
    OUT / "class_weight_report.csv",
    index=False
)

assert len(report) == 3
assert report["missing_after"].eq(0).all()

# ==================================================
# 12. SCIENTIFIC FIGURES
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "legend.frameon": False
})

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

# FIGURE 12 - CLASS WEIGHTS

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(3)

for i, label in enumerate([0, 1]):

    values = class_weights.loc[
        class_weights["class"].eq(label)
    ].set_index(
        "horizon_seconds"
    ).reindex(HORIZONS)["class_weight"]

    bars = ax.bar(
        x + (i-0.5)*0.35,
        values,
        width=0.35,
        color=["#28658C", "#8055A5"][i],
        label=["Negative", "Positive"][i]
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.3f}" for v in values],
        padding=4
    )

ax.set_xticks(
    x, ["1 min", "3 min", "5 min"]
)

ax.set_ylabel("Class weight")
ax.set_title("Balanced class weights by prediction horizon")
ax.set_ylim(0, 17)
ax.legend()
ax.grid(axis="y", alpha=0.15)

save(fig, "fig12_balanced_class_weights")

# FIGURE 13 - MISSING DATA BEFORE PREPROCESSING

fig, ax = plt.subplots(figsize=(9, 5.5))

missing_percentages = []

for horizon in HORIZONS:

    frame = details[
        details["horizon_seconds"].eq(horizon)
    ]

    missing_percentages.append(
        frame["missing_percent_before"].to_numpy()
    )

ax.boxplot(
    missing_percentages,
    showmeans=True,
    patch_artist=True,
    boxprops={"facecolor": "#BFA9DB"}
)

ax.set_xticks(
    [1, 2, 3],
    ["1 min", "3 min", "5 min"]
)

ax.set_ylabel("Missing values per feature (%)")
ax.set_title("Missing values before median imputation")
ax.grid(axis="y", alpha=0.15)

save(fig, "fig13_missing_values_before_imputation")

# FIGURE 14 - STANDARDIZATION EXAMPLES

assert example_distributions

n = len(example_distributions)

fig, axes = plt.subplots(
    n, 2,
    figsize=(12, 3.3*n),
    squeeze=False
)

for i, (feature, values) in enumerate(
    example_distributions.items()
):

    axes[i, 0].hist(
        values["original"],
        bins=40,
        color="#28658C",
        alpha=0.85
    )

    axes[i, 0].set_title(
        f"{feature} - before scaling"
    )

    axes[i, 1].hist(
        values["scaled"],
        bins=40,
        color="#8055A5",
        alpha=0.85
    )

    axes[i, 1].set_title(
        f"{feature} - after scaling"
    )

    axes[i, 0].set_ylabel("Observations")

    axes[i, 1].set_xlabel(
        "Standardized value"
    )

fig.suptitle(
    "Effect of standardization - Train, horizon 60s"
)

save(fig, "fig14_standardization_distributions")

# ==================================================
# 13. REPORT-READY DOCUMENTATION
# ==================================================

lines = [
    "# K09 - Supervised preprocessing",
    "",
    "## Methodology",
    "",
    "- Median imputation fitted on Train.",
    "- StandardScaler fitted on imputed Train.",
    "- Six service categories encoded with OneHotEncoder.",
    "- Unknown service categories rejected.",
    "- No synthetic oversampling.",
    "- Balanced weights computed separately per horizon.",
    "- Saved preprocessors verified by reloaded inference.",
    "",
    "## Results",
    "",
    "| Horizon | Rows | Numeric | One-hot | Final features | Missing before | Missing after |",
    "|---|---:|---:|---:|---:|---:|---:|"
]

for r in report.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.training_rows} | "
        f"{r.numeric_features} | "
        f"{r.one_hot_features} | "
        f"{r.transformed_features} | "
        f"{r.missing_before} | "
        f"{r.missing_after} |"
    )

lines.extend([
    "",
    "## Class imbalance",
    "",
    "| Horizon | Negative weight | Positive weight |",
    "|---|---:|---:|"
])

for r in report.itertuples():

    lines.append(
        f"| {r.horizon_seconds}s | "
        f"{r.weight_negative:.6f} | "
        f"{r.weight_positive:.6f} |"
    )

lines.extend([
    "",
    "## Scientific safeguards",
    "",
    "- Validation and Test were not accessed.",
    "- Original observed values preserved during imputation.",
    "- Standardization does not imply Gaussian distributions.",
    "- Class weighting does not change class frequencies.",
    "- Fold-specific preprocessing is required for cross-validation.",
    "- Feature selection must also be refitted inside CV folds.",
    "- No classifier has been trained.",
    "",
    "## Figures",
    ""
])

for name in generated:
    lines.append(
        f"- results/figures/k09/{name}.png"
    )

report_path = Path(
    "docs/k09_supervised_preprocessing.md"
)

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

# ==================================================
# 14. FINAL VALIDATION
# ==================================================

summary["status"] = "passed"
summary["saved_preprocessors"] = 3
summary["serialization_verified"] = True
summary["figures"] = generated
summary["figure_count"] = len(generated)
summary["report_path"] = str(report_path)

assert len(generated) == 3

with open(
    OUT / "preprocessing_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

print("\n=== FINAL PREPROCESSING SUMMARY ===")

print(
    report[
        [
            "horizon_seconds",
            "training_rows",
            "numeric_features",
            "one_hot_features",
            "transformed_features",
            "missing_before",
            "missing_after",
            "weight_negative",
            "weight_positive"
        ]
    ].round(5).to_string(index=False)
)

print("\nSaved preprocessors: 3")
print("New scientific figures:", len(generated))
print("Serialization verified: True")
print("Validation accessed: False")
print("Test accessed: False")
print("Classifier trained: False")
print("Report:", report_path)

print("\nSUPERVISED PREPROCESSING: PASS")
