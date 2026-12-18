import json
from urllib.request import Request, urlopen

import pandas as pd

KEYS = ["run_id", "epoch", "service"]

features = pd.read_parquet(
    "data/processed/banking/features_validation.parquet"
)

states = pd.read_parquet(
    "data/processed/banking/critical_states_validation.parquet"
)

data = features.merge(
    states[KEYS + ["scenario", "phase"]],
    on=KEYS,
    validate="one_to_one",
)

runs = sorted(
    data.loc[data.scenario.eq("S04"), "run_id"].unique()
)

run = runs[0]

frame = data[data.run_id.eq(run)]

baseline = frame[frame.phase.eq("baseline")]

incident = frame[frame.phase.eq("incident")]

start = incident.epoch.min()

incident = incident[
    incident.epoch.lt(start + 120)
]

columns = [
    "service",
    "epoch",
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "error_rate_percent",
]

payload = {
    "baseline": json.loads(
        baseline[columns].to_json(orient="records")
    ),
    "incident": json.loads(
        incident[columns].to_json(orient="records")
    ),
}

request = Request(
    "http://127.0.0.1:8010/diagnosis",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urlopen(request) as response:

    result = json.load(response)

print("Experiment:", run)
print(json.dumps(result, indent=2))

assert result["status"] == "diagnosis_available"

print("\nRCA API TEST: PASS")
