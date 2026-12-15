from pathlib import Path

SCRIPTS = Path("scripts")

rules = {
    "consolidate_banking_data.py": [
        ('inventory["split"] == "train"',
         'inventory["split"] == SPLIT'),

        ('metadata["split"] == "train"',
         'metadata["split"] == SPLIT'),

        ('"consolidated_train.parquet"',
         'f"consolidated_{SPLIT}.parquet"'),

        ('"labels_train.parquet"',
         'f"labels_{SPLIT}.parquet"'),

        ('"split": "train"',
         '"split": SPLIT'),

        ('"training_only": True',
         '"partition_only": True'),

        ('Training experiments:',
         'Partition experiments:'),

        ('"No training experiments available"',
         'f"No {SPLIT} experiments available"'),

        ('REPORTS / "consolidation_report.json"',
         'REPORTS / report_name("consolidation_report.json")')
    ],

    "build_temporal_features.py": [
        ('"consolidated_train.parquet"',
         'f"consolidated_{SPLIT}.parquet"'),

        ('"features_train.parquet"',
         'f"features_{SPLIT}.parquet"'),

        ('"features_train.parquet.tmp"',
         'f"features_{SPLIT}.parquet.tmp"'),

        ('"split": "train"',
         '"split": SPLIT'),

        ('ROOT / "feature_manifest.json"',
         'ROOT / report_name("feature_manifest.json")'),

        ('REPORTS / "feature_engineering_report.json"',
         'REPORTS / report_name("feature_engineering_report.json")')
    ],

    "build_critical_states.py": [
        ('"consolidated_train.parquet"',
         'f"consolidated_{SPLIT}.parquet"'),

        ('"labels_train.parquet"',
         'f"labels_{SPLIT}.parquet"'),

        ('"critical_states_train.parquet"',
         'f"critical_states_{SPLIT}.parquet"'),

        ('"critical_events_train.csv"',
         'f"critical_events_{SPLIT}.csv"'),

        ('REPORTS / "critical_state_report.json"',
         'REPORTS / report_name("critical_state_report.json")')
    ],

    "build_prediction_labels.py": [
        ('"features_train.parquet"',
         'f"features_{SPLIT}.parquet"'),

        ('"critical_states_train.parquet"',
         'f"critical_states_{SPLIT}.parquet"'),

        ('"critical_events_train.csv"',
         'f"critical_events_{SPLIT}.csv"'),

        ('"prediction_labels_train.parquet"',
         'f"prediction_labels_{SPLIT}.parquet"'),

        ('"prediction_labels_train.parquet.tmp"',
         'f"prediction_labels_{SPLIT}.parquet.tmp"'),

        ('"split": "train"',
         '"split": SPLIT'),

        ('REPORTS / "prediction_label_report.json"',
         'REPORTS / report_name("prediction_label_report.json")')
    ]
}

marker = (
    "from banking_pipeline_config "
    "import SPLIT, report_name"
)

pending = {}

for filename, replacements in rules.items():

    path = SCRIPTS / filename

    source = path.read_text(
        encoding="utf-8-sig"
    )

    if marker in source:
        print(f"{filename}: ALREADY PATCHED")
        continue

    anchor = "from pathlib import Path"

    if source.count(anchor) != 1:
        raise RuntimeError(
            f"Import anchor mismatch: {filename}"
        )

    source = source.replace(
        anchor,
        anchor + "\n" + marker,
        1
    )

    for old, new in replacements:

        if old not in source:
            raise RuntimeError(
                f"Pattern missing in {filename}: {old}"
            )

        source = source.replace(old, new)

    compile(source, filename, "exec")

    pending[path] = source


# Only write after all transformations compile.

for path, source in pending.items():

    path.write_text(
        source,
        encoding="utf-8"
    )

    print(f"{path.name}: PASS")

print("\nPIPELINE GENERALIZATION COMPLETED")
