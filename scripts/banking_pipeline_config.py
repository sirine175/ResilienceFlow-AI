import os
from pathlib import Path

SPLIT = os.environ.get("RF_DATA_SPLIT", "train")

if SPLIT not in {"train", "validation", "test"}:
    raise ValueError(f"Invalid split: {SPLIT}")

if SPLIT == "test" and os.environ.get(
    "RF_ALLOW_TEST"
) != "1":
    raise RuntimeError(
        "Test partition locked until final evaluation"
    )


def report_name(filename):

    if SPLIT == "train":
        return filename

    path = Path(filename)

    return f"{path.stem}_{SPLIT}{path.suffix}"
