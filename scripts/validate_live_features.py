import pandas as pd

from src.data_engineering.live_features import (
    prepare_features,
    KEYS,
)

raw = pd.read_parquet(
    "data/processed/banking/consolidated_validation.parquet"
)

expected = pd.read_parquet(
    "data/processed/banking/features_validation.parquet"
)

run = sorted(raw.run_id.unique())[0]

actual = prepare_features(
    raw[raw.run_id.eq(run)]
)

expected = expected[
    expected.run_id.eq(run)
].sort_values(KEYS).reset_index(drop=True)

columns = [
    col for col in expected.columns
    if col not in ["timestamp"]
]

pd.testing.assert_frame_equal(
    actual[columns].reset_index(drop=True),
    expected[columns],
    check_dtype=False,
    rtol=1e-9,
    atol=1e-9,
)

print("Training-serving feature parity: PASS")
print("Features:", len(actual.columns) - 5)
