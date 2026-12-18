"""Part E: send 200 simulated requests through the API, report latency percentiles, show sample
log lines and the monitoring metrics.  Run from the repo root:
    python scripts/partE_serving_verification.py
"""
import atexit
import os
import sys

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

from app.main import app  # noqa: E402
from mlops.monitoring import LOG_PATH, monitor  # noqa: E402

REPORT_PATH = "reports/partE_serving_and_responsible_ai.md"
report = []


def write_report():
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "a", encoding="utf-8") as fh:
        fh.write("\n".join(report))
    print(f"\nwritten (appended): {REPORT_PATH}")


atexit.register(write_report)

RAW_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
           "weather", "payment_mode", "promo_used", "rider_load"]

test = pd.read_csv("data/test.csv")
clean = test.dropna(subset=RAW_COLS)
sample = clean[RAW_COLS].sample(100, random_state=42, replace=False).to_dict(orient="records")

with TestClient(app) as client:
    for i, row in enumerate(sample):
        endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        r = client.post(endpoint, json=row)
        assert r.status_code == 200, f"request {i} to {endpoint} failed: {r.status_code} {r.text}"
    # Send the same 100 rows again (200 requests total), alternating endpoints the other way.
    for i, row in enumerate(sample):
        endpoint = "/predict/cancel-risk" if i % 2 == 0 else "/predict/eta"
        r = client.post(endpoint, json=row)
        assert r.status_code == 200, f"request {100+i} to {endpoint} failed: {r.status_code} {r.text}"

pct = monitor.percentiles()
print(f"Sent 200 requests (100 rows, each through both endpoints, alternating order).")
print(f"total_predictions = {monitor.total_predictions}, total_errors = {monitor.total_errors}")
print(f"cancel_flag_share (last 100 cancel-risk predictions flagged) = {monitor.cancel_flag_share:.3f}")
print(f"Latency (ms): P50 = {pct[50]:.3f}, P95 = {pct[95]:.3f}, P99 = {pct[99]:.3f}")

with open(LOG_PATH, encoding="utf-8") as fh:
    all_lines = [line.rstrip("\n") for line in fh if line.strip()]
sample_lines = all_lines[-20:]
print(f"\n{len(all_lines)} lines in {LOG_PATH}; last 20 sample lines:")
for line in sample_lines:
    print("  " + line)

report += [
    "## Task 4: structured logging and metrics\n",
    f"Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored) with "
    "`timestamp`, `endpoint`, `model_version` and `prediction` only; never the raw request body "
    "or any personal data. `mlops/monitoring.py` keeps a counter (total predictions, total "
    "errors), a gauge (the share of the last 100 cancel-risk predictions that were flagged) and a "
    "latency distribution, exposed at `GET /metrics`.\n",
    "**200 simulated requests** were sent through FastAPI's `TestClient` (100 real rows of "
    "`data/test.csv`, each through both `/predict/eta` and `/predict/cancel-risk`, in alternating "
    "order), all returning 200.\n",
    "| Metric | Value |",
    "|---|---|",
    f"| total_predictions | {monitor.total_predictions} |",
    f"| total_errors | {monitor.total_errors} |",
    f"| cancel_flag_share (last 100) | {monitor.cancel_flag_share:.3f} |",
    f"| Latency P50 (ms) | {pct[50]:.3f} |",
    f"| Latency P95 (ms) | {pct[95]:.3f} |",
    f"| Latency P99 (ms) | {pct[99]:.3f} |\n",
    "**Why P99 matters more than the mean latency:** the mean can look fine while a meaningful "
    "share of real users still wait far longer than that, because a few very slow requests pull "
    "the mean up only a little but push the P99 up a lot; P99 is what the slowest-affected "
    "customers actually experience, which is what a latency service-level objective should "
    "protect.\n",
    f"**{len(all_lines)} total log lines; last 20 sample lines "
    "(timestamp, endpoint, model_version, prediction only -- no personal data, no request body):**\n",
    "```",
] + sample_lines + ["```\n"]