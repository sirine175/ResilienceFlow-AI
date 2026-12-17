from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("results/validation/k11")
FIG = Path("results/figures/k11")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

lr = pd.read_csv(
    "results/validation/logistic_regression/"
    "evaluation_final_metrics.csv"
)

lr = lr[lr["variant"] == "standard"].copy()
lr["algorithm"] = "logistic_regression"

trees = pd.read_csv(
    "results/validation/tree_models/evaluation_metrics.csv"
)

cols = [
    "algorithm",
    "horizon_seconds",
    "rows",
    "precision",
    "recall",
    "f1",
    "f2",
    "roc_auc",
    "average_precision",
    "false_positive_rate",
    "brier_score",
]

comparison = pd.concat(
    [lr[cols], trees[cols]],
    ignore_index=True,
)

comparison = comparison.sort_values(
    ["horizon_seconds", "f2"],
    ascending=[True, False],
)

assert len(comparison) == 9
assert comparison.groupby(
    "horizon_seconds"
)["rows"].nunique().eq(1).all()

comparison.to_csv(
    OUT / "model_comparison.csv",
    index=False,
)

print("=== MODEL COMPARISON ===")
print(comparison.round(5).to_string(index=False))

selected = comparison.groupby(
    "horizon_seconds"
).head(1).copy()

manifest = {"selection_metric": "f2", "models": []}

for row in selected.itertuples():

    h = int(row.horizon_seconds)
    algorithm = row.algorithm

    if algorithm == "logistic_regression":
        path = Path(
            "models/logistic_regression/calibrated/"
            f"lr_{h}s_standard_calibrated.joblib"
        )
    else:
        path = Path(
            "models/tree_models/calibrated/"
            f"{algorithm}_{h}s_calibrated.joblib"
        )

    assert path.exists(), path

    manifest["models"].append({
        "horizon_seconds": h,
        "algorithm": algorithm,
        "artifact": path.as_posix(),
        "validation_f2": float(row.f2),
    })

manifest["test_accessed"] = False

(OUT / "selected_models.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

selected.to_csv(
    OUT / "selected_models.csv",
    index=False,
)

pivot = comparison.pivot(
    index="horizon_seconds",
    columns="algorithm",
    values="f2",
)

pivot = pivot[
    ["logistic_regression", "random_forest", "xgboost"]
]

pivot.columns = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
]

pivot.index = ["1 min", "3 min", "5 min"]

ax = pivot.plot(
    kind="bar",
    figsize=(10, 5.5),
    color=["#64748b", "#0891b2", "#7c3aed"],
    width=0.75,
)

ax.set_title("Comparaison des modeles de prediction")
ax.set_ylabel("F2-score")
ax.set_xlabel("Horizon de prediction")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.tight_layout()

plt.savefig(
    FIG / "model_comparison_f2.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    FIG / "model_comparison_f2.svg",
    bbox_inches="tight",
)

plt.close()

print("\n=== SELECTED MODELS ===")
print(selected.round(5).to_string(index=False))

print("\n=== SAFEGUARDS ===")
print("Selection criterion: F2-score")
print("Models selected: 3")
print("Models refitted: False")
print("Test accessed: False")
print("Scientific figures: 1")

print("\nMODEL SELECTION: PASS")
