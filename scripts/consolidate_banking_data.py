import json
import math

from pathlib import Path
from banking_pipeline_config import SPLIT, report_name

import numpy as np
import pandas as pd


ROOT = Path("data/processed/banking")
REPORTS = Path("results/validation/data_engineering")

ROOT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

KEYS = ["run_id", "epoch", "service"]

SERVICES = {
    "auth",
    "customer",
    "account",
    "payment",
    "transfer",
    "notification"
}

METRICS = [
    "availability",
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "request_throughput",
    "error_rate_percent",
    "transaction_throughput"
]

LABELS = [
    "phase",
    "scenario",
    "injection_active",
    "root_injected_here",
    "root_cause",
    "history_within_run"
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


inventory = pd.read_csv(
    ROOT / "experiment_inventory.csv"
)

# Work only with training experiments.
# Validation and test remain untouched.

inventory = inventory[
    inventory["split"] == SPLIT
].copy()

require(
    len(inventory) > 0,
    f"No {SPLIT} experiments available"
)

require(
    inventory["experiment_id"].is_unique,
    "Duplicate experiment IDs"
)

observations = []
targets = []
run_reports = []

print("\n=== BANKING DATA CONSOLIDATION ===")

for item in inventory.to_dict("records"):

    run_id = item["run_id"]
    folder = Path(item["data_path"])

    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8-sig"
        )
    )

    quality = json.loads(
        (folder / "quality.json").read_text(
            encoding="utf-8-sig"
        )
    )

    require(
        metadata["status"] == "completed"
        and metadata["profile"] == "full"
        and metadata["split"] == SPLIT,
        f"Invalid metadata: {run_id}"
    )

    require(
        metadata["experiment_id"] == item["experiment_id"]
        and metadata["run_id"] == run_id,
        f"Metadata mismatch: {run_id}"
    )

    metrics = pd.read_csv(folder / "metrics.csv")
    labels = pd.read_csv(folder / "labels.csv")

    require(
        set(KEYS + METRICS + ["timestamp"])
        .issubset(metrics.columns),
        f"Missing metric columns: {run_id}"
    )

    require(
        set(KEYS + LABELS).issubset(labels.columns),
        f"Missing label columns: {run_id}"
    )

    metrics = metrics[KEYS + ["timestamp"] + METRICS].copy()
    labels = labels[KEYS + LABELS].copy()

    for df in [metrics, labels]:

        require(
            not df[KEYS].isna().any().any(),
            f"Missing key: {run_id}"
        )

        require(
            not df.duplicated(KEYS).any(),
            f"Duplicate key: {run_id}"
        )

        require(
            df["run_id"].eq(run_id).all(),
            f"Run ID mismatch: {run_id}"
        )

        require(
            set(df["service"]) == SERVICES,
            f"Invalid services: {run_id}"
        )

        df["epoch"] = pd.to_numeric(
            df["epoch"], errors="raise"
        )

        require(
            np.isfinite(df["epoch"]).all()
            and df["epoch"].mod(1).eq(0).all(),
            f"Invalid epoch: {run_id}"
        )

        df["epoch"] = df["epoch"].astype("int64")

    require(
        len(metrics) == quality["total_rows"],
        f"Incomplete metrics: {run_id}"
    )

    require(
        len(metrics) == len(labels),
        f"Metrics/labels row mismatch: {run_id}"
    )

    require(
        set(metrics[KEYS].itertuples(index=False, name=None))
        ==
        set(labels[KEYS].itertuples(index=False, name=None)),
        f"Metrics/labels key mismatch: {run_id}"
    )

    # Verify the exact sampling grid.

    first_epoch = math.ceil(
        metadata["phases"][0]["start_epoch"] / 10
    ) * 10

    last_epoch = math.floor(
        metadata["end_epoch"] / 10
    ) * 10

    expected_epochs = list(
        range(first_epoch, last_epoch + 1, 10)
    )

    require(
        int(quality["step_seconds"]) == 10,
        f"Sampling interval mismatch: {run_id}"
    )

    require(
        len(expected_epochs) == quality["time_points"],
        f"Time point count mismatch: {run_id}"
    )

    for service, group in metrics.groupby("service"):

        require(
            sorted(group["epoch"].tolist())
            == expected_epochs,
            f"Sampling grid mismatch: {run_id}/{service}"
        )

    parsed_time = pd.to_datetime(
        metrics["timestamp"],
        utc=True,
        errors="raise"
    )

    expected_time = pd.to_datetime(
        metrics["epoch"],
        unit="s",
        utc=True
    )

    require(
        parsed_time.eq(expected_time).all(),
        f"Timestamp mismatch: {run_id}"
    )

    metrics["timestamp"] = parsed_time

    # Numeric validation.
    # Missing measurements remain missing.

    for column in METRICS:

        metrics[column] = pd.to_numeric(
            metrics[column],
            errors="raise"
        )

        values = metrics[column].dropna()

        require(
            np.isfinite(values).all(),
            f"Infinite value: {run_id}/{column}"
        )

        require(
            values.ge(0).all(),
            f"Negative value: {run_id}/{column}"
        )

        require(
            len(values) == quality["coverage"][column]["available"],
            f"Coverage mismatch: {run_id}/{column}"
        )

    require(
        metrics["availability"].dropna().isin([0, 1]).all(),
        f"Invalid availability: {run_id}"
    )

    require(
        metrics["error_rate_percent"]
        .dropna().le(100.000001).all(),
        f"Invalid error rate: {run_id}"
    )

    metrics["transaction_applicable"] = (
        metrics["service"].isin(
            ["payment", "transfer"]
        ).astype("int8")
    )

    require(
        metrics.loc[
            metrics["transaction_applicable"] == 0,
            "transaction_throughput"
        ].isna().all(),
        f"Unexpected transaction metric: {run_id}"
    )

    # Explicit missing-value indicators.

    for column in METRICS:

        metrics[f"{column}_missing"] = (
            metrics[column].isna().astype("int8")
        )

    # Labels remain in a separate table.

    for column in [
        "injection_active",
        "root_injected_here",
        "history_within_run"
    ]:

        require(
            labels[column].isin([0, 1]).all(),
            f"Invalid binary label: {run_id}/{column}"
        )

    require(
        labels["scenario"].eq(item["scenario"]).all(),
        f"Scenario mismatch: {run_id}"
    )

    metrics["experiment_id"] = item["experiment_id"]
    labels["experiment_id"] = item["experiment_id"]

    observations.append(metrics)
    targets.append(labels)

    run_reports.append({
        "run_id": run_id,
        "experiment_id": item["experiment_id"],
        "rows": len(metrics),
        "time_points": len(expected_epochs),
        "missing_values": {
            col: int(metrics[col].isna().sum())
            for col in METRICS
        }
    })

    print(
        f"{item['experiment_id']} | "
        f"{len(metrics)} rows | PASS"
    )


data = pd.concat(
    observations,
    ignore_index=True
)

labels = pd.concat(
    targets,
    ignore_index=True
)

data = data.sort_values(
    ["run_id", "service", "epoch"]
).reset_index(drop=True)

labels = labels.sort_values(
    ["run_id", "service", "epoch"]
).reset_index(drop=True)

require(
    not data.duplicated(KEYS).any(),
    "Global duplicate observations"
)

require(
    data[KEYS].equals(labels[KEYS]),
    "Global alignment failure"
)

require(
    not set(LABELS).intersection(data.columns),
    "Label leakage detected"
)

print("\n=== CONSOLIDATED DATASET ===")

print(f"Partition experiments: {len(inventory)}")
print(f"Observation rows: {len(data)}")
print(f"Observation columns: {len(data.columns)}")
print(f"Label rows: {len(labels)}")
print(f"Label columns: {len(labels.columns)}")

print("\n=== MISSING VALUES ===")

for column in METRICS:

    missing = int(data[column].isna().sum())

    print(
        f"{column:25} | "
        f"{missing:6} | "
        f"{100 * missing / len(data):.2f}%"
    )

applicable = data["transaction_applicable"] == 1

print(
    "\nTransaction coverage where applicable:",
    round(
        100 * data.loc[
            applicable,
            "transaction_throughput"
        ].notna().mean(),
        2
    ),
    "%"
)

report = {
    "split": SPLIT,
    "experiments": len(inventory),
    "observation_rows": len(data),
    "observation_columns": len(data.columns),
    "label_rows": len(labels),
    "label_columns": len(labels.columns),
    "runs": run_reports,
    "checks": {
        "unique_keys": True,
        "sampling_grid": True,
        "metrics_labels_alignment": True,
        "numeric_validation": True,
        "labels_separated": True,
        "partition_only": True
    }
}

# Write temporary files before replacing outputs.

for df, filename in [
    (data, f"consolidated_{SPLIT}.parquet"),
    (labels, f"labels_{SPLIT}.parquet")
]:

    destination = ROOT / filename
    temporary = ROOT / (filename + ".tmp")

    df.to_parquet(
        temporary,
        index=False,
        engine="pyarrow"
    )

    temporary.replace(destination)

(REPORTS / report_name("consolidation_report.json")).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== SCIENTIFIC CHECKS ===")

for check in report["checks"]:
    print(f"{check}: PASS")

print("\nBANKING DATA CONSOLIDATION COMPLETED")
