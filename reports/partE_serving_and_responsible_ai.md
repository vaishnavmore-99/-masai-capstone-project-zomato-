## Task 4: structured logging and metrics

Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored) with `timestamp`, `endpoint`, `model_version` and `prediction` only; never the raw request body or any personal data. `mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (the share of the last 100 cancel-risk predictions that were flagged) and a latency distribution, exposed at `GET /metrics`.

**200 simulated requests** were sent through FastAPI's `TestClient` (100 real rows of `data/test.csv`, each through both `/predict/eta` and `/predict/cancel-risk`, in alternating order), all returning 200.

| Metric | Value |
|---|---|
| total_predictions | 200 |
| total_errors | 0 |
| cancel_flag_share (last 100) | 0.110 |
| Latency P50 (ms) | 11.717 |
| Latency P95 (ms) | 25.330 |
| Latency P99 (ms) | 49.766 |

**Why P99 matters more than the mean latency:** the mean can look fine while a meaningful share of real users still wait far longer than that, because a few very slow requests pull the mean up only a little but push the P99 up a lot; P99 is what the slowest-affected customers actually experience, which is what a latency service-level objective should protect.

**200 total log lines; last 20 sample lines (timestamp, endpoint, model_version, prediction only -- no personal data, no request body):**

```
{"timestamp": 1797598217.1859045, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.08087816661442573}
{"timestamp": 1797598217.1887102, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 55.231938750601664}
{"timestamp": 1797598217.2039242, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.04786985496233364}
{"timestamp": 1797598217.2200117, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 52.06669661742194}
{"timestamp": 1797598217.2409801, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.07992517156250341}
{"timestamp": 1797598217.2519622, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 36.26611682337043}
{"timestamp": 1797598217.2519622, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.24825302827370516}
{"timestamp": 1797598217.2679875, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 53.81661440078818}
{"timestamp": 1797598217.2926996, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.042855412577231536}
{"timestamp": 1797598217.2997353, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 65.59750087200764}
{"timestamp": 1797598217.315381, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.11628986246815924}
{"timestamp": 1797598217.3310914, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 64.20275108726929}
{"timestamp": 1797598217.3467634, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.03049870183370871}
{"timestamp": 1797598217.3625562, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 41.47500664880832}
{"timestamp": 1797598217.378584, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.08133679279508621}
{"timestamp": 1797598217.3946323, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 36.34919222637219}
{"timestamp": 1797598217.4111626, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.021525260282138508}
{"timestamp": 1797598217.4256735, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 71.83184765511989}
{"timestamp": 1797598217.4408376, "endpoint": "/predict/cancel-risk", "model_version": "2ce6436ba273", "prediction": 0.014657004903736597}
{"timestamp": 1797598217.4594076, "endpoint": "/predict/eta", "model_version": "2b9775a06b84", "prediction": 44.320229758367155}
```
# Part E: serving, MLOps and responsible AI

## Task 6(i): fairness

At the chosen cancel-risk threshold (0.10), per city on the test set:

| City | Orders | Selection rate | TPR | FPR | Precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.1795 | 0.5152 | 0.1567 | 0.1828 |
| Delhi | 450 | 0.1489 | 0.5600 | 0.1247 | 0.2090 |
| Hyderabad | 426 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 0.2210 | 0.6552 | 0.1956 | 0.1638 |
| Pune | 473 | 0.1670 | 0.5854 | 0.1273 | 0.3038 |

- **Demographic parity difference** (largest minus smallest selection rate across cities): **0.0721**.
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.1400**.
- **Selection ratio** (smallest selection rate divided by largest): **0.6739** (flagged, below the 0.80 rule of thumb).

**Honest interpretation (rewrite in your own words):** [State plainly which city has the highest and lowest selection rate and whether that gap tracks a real difference in cancellation behaviour (compare selection rate with each city's actual cancellation rate) or looks like the model treating equally-risky orders differently by city. Note that a small demographic parity difference does not guarantee fairness if the underlying true cancellation rates genuinely differ by city: forcing equal selection rates across cities with different true risk would itself be a trade-off (it would lower precision in high-risk cities and lower recall in low-risk ones).]

**One mitigation and its trade-off:** [for example: apply a city-specific threshold chosen so each city's selection rate is closer to the overall rate, rather than one global threshold; trade-off: this raises the false-positive rate in some cities to equalise selection rate, which means more unnecessary confirmation calls there, and it requires justifying to customers why the same risk score leads to different actions in different cities.]
# Part E: serving, MLOps and responsible AI

## Task 6(i): fairness

At the chosen cancel-risk threshold (0.10), per city on the test set:

| City | Orders | Selection rate | TPR | FPR | Precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.1795 | 0.5152 | 0.1567 | 0.1828 |
| Delhi | 450 | 0.1489 | 0.5600 | 0.1247 | 0.2090 |
| Hyderabad | 426 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 0.2210 | 0.6552 | 0.1956 | 0.1638 |
| Pune | 473 | 0.1670 | 0.5854 | 0.1273 | 0.3038 |

- **Demographic parity difference** (largest minus smallest selection rate across cities): **0.0721**.
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.1400**.
- **Selection ratio** (smallest selection rate divided by largest): **0.6739** (flagged, below the 0.80 rule of thumb).

**Honest interpretation (rewrite in your own words):** [State plainly which city has the highest and lowest selection rate and whether that gap tracks a real difference in cancellation behaviour (compare selection rate with each city's actual cancellation rate) or looks like the model treating equally-risky orders differently by city. Note that a small demographic parity difference does not guarantee fairness if the underlying true cancellation rates genuinely differ by city: forcing equal selection rates across cities with different true risk would itself be a trade-off (it would lower precision in high-risk cities and lower recall in low-risk ones).]

**One mitigation and its trade-off:** [for example: apply a city-specific threshold chosen so each city's selection rate is closer to the overall rate, rather than one global threshold; trade-off: this raises the false-positive rate in some cities to equalise selection rate, which means more unnecessary confirmation calls there, and it requires justifying to customers why the same risk score leads to different actions in different cities.]

## Task 6(iv): human oversight

Bands are derived from the Part B Stage 2 cost sweep: the chosen cost-optimal threshold (0.10) is where action begins; a second, higher band (0.30) escalates from an automated message to a human phone call.

| Risk band | Action | Orders per 1,000 | Cost implication |
|---|---|---|---|
| [0.00, 0.10) | no action | 820.2 | expected cost if left unflagged: about 3210.7 INR per 1,000 orders in missed cancellations |
| [0.10, 0.30) | proactive confirmation message | 144.6 | a message costs about 15 INR each if the order was not actually going to cancel |
| [0.30, 1.01) | human support call | 35.1 | a call is more costly per order than a message, reserved for the highest-risk band |
# Part E: serving, MLOps and responsible AI

## Task 6(i): fairness

At the chosen cancel-risk threshold (0.10), per city on the test set:

| City | Orders | Selection rate | TPR | FPR | Precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.1795 | 0.5152 | 0.1567 | 0.1828 |
| Delhi | 450 | 0.1489 | 0.5600 | 0.1247 | 0.2090 |
| Hyderabad | 426 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 0.2210 | 0.6552 | 0.1956 | 0.1638 |
| Pune | 473 | 0.1670 | 0.5854 | 0.1273 | 0.3038 |

- **Demographic parity difference** (largest minus smallest selection rate across cities): **0.0721**.
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.1400**.
- **Selection ratio** (smallest selection rate divided by largest): **0.6739** (flagged, below the 0.80 rule of thumb).

**Honest interpretation (rewrite in your own words):** [State plainly which city has the highest and lowest selection rate and whether that gap tracks a real difference in cancellation behaviour (compare selection rate with each city's actual cancellation rate) or looks like the model treating equally-risky orders differently by city. Note that a small demographic parity difference does not guarantee fairness if the underlying true cancellation rates genuinely differ by city: forcing equal selection rates across cities with different true risk would itself be a trade-off (it would lower precision in high-risk cities and lower recall in low-risk ones).]

**One mitigation and its trade-off:** [for example: apply a city-specific threshold chosen so each city's selection rate is closer to the overall rate, rather than one global threshold; trade-off: this raises the false-positive rate in some cities to equalise selection rate, which means more unnecessary confirmation calls there, and it requires justifying to customers why the same risk score leads to different actions in different cities.]

## Task 6(iv): human oversight

Bands are derived from the Part B Stage 2 cost sweep: the chosen cost-optimal threshold (0.10) is where action begins; a second, higher band (0.30) escalates from an automated message to a human phone call.

| Risk band | Action | Orders per 1,000 | Cost implication |
|---|---|---|---|
| [0.00, 0.10) | no action | 820.2 | expected cost if left unflagged: about 3210.7 INR per 1,000 orders in missed cancellations |
| [0.10, 0.30) | proactive confirmation message | 144.6 | a message costs about 15 INR each if the order was not actually going to cancel |
| [0.30, 1.01) | human support call | 35.1 | a call is more costly per order than a message, reserved for the highest-risk band |
# Part E: serving, MLOps and responsible AI

## Task 6(i): fairness

At the chosen cancel-risk threshold (0.10), per city on the test set:

| City | Orders | Selection rate | TPR | FPR | Precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.1795 | 0.5152 | 0.1567 | 0.1828 |
| Delhi | 450 | 0.1489 | 0.5600 | 0.1247 | 0.2090 |
| Hyderabad | 426 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 0.2210 | 0.6552 | 0.1956 | 0.1638 |
| Pune | 473 | 0.1670 | 0.5854 | 0.1273 | 0.3038 |

- **Demographic parity difference** (largest minus smallest selection rate across cities): **0.0721**.
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.1400**.
- **Selection ratio** (smallest selection rate divided by largest): **0.6739** (flagged, below the 0.80 rule of thumb).

**Honest interpretation (rewrite in your own words):** [State plainly which city has the highest and lowest selection rate and whether that gap tracks a real difference in cancellation behaviour (compare selection rate with each city's actual cancellation rate) or looks like the model treating equally-risky orders differently by city. Note that a small demographic parity difference does not guarantee fairness if the underlying true cancellation rates genuinely differ by city: forcing equal selection rates across cities with different true risk would itself be a trade-off (it would lower precision in high-risk cities and lower recall in low-risk ones).]

**One mitigation and its trade-off:** [for example: apply a city-specific threshold chosen so each city's selection rate is closer to the overall rate, rather than one global threshold; trade-off: this raises the false-positive rate in some cities to equalise selection rate, which means more unnecessary confirmation calls there, and it requires justifying to customers why the same risk score leads to different actions in different cities.]

## Task 6(iv): human oversight

Bands are derived from the Part B Stage 2 cost sweep: the chosen cost-optimal threshold (0.10) is where action begins; a second, higher band (0.30) escalates from an automated message to a human phone call.

| Risk band | Action | Orders per 1,000 | Cost implication |
|---|---|---|---|
| [0.00, 0.10) | no action | 820.2 | expected cost if left unflagged: about 3210.7 INR per 1,000 orders in missed cancellations |
| [0.10, 0.30) | proactive confirmation message | 144.6 | a message costs about 15 INR each if the order was not actually going to cancel |
| [0.30, 1.01) | human support call | 35.1 | a call is more costly per order than a message, reserved for the highest-risk band |
# Part E: serving, MLOps and responsible AI

## Task 6(i): fairness

At the chosen cancel-risk threshold (0.10), per city on the test set:

| City | Orders | Selection rate | TPR | FPR | Precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.1795 | 0.5152 | 0.1567 | 0.1828 |
| Delhi | 450 | 0.1489 | 0.5600 | 0.1247 | 0.2090 |
| Hyderabad | 426 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 0.2210 | 0.6552 | 0.1956 | 0.1638 |
| Pune | 473 | 0.1670 | 0.5854 | 0.1273 | 0.3038 |

- **Demographic parity difference** (largest minus smallest selection rate across cities): **0.0721**.
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.1400**.
- **Selection ratio** (smallest selection rate divided by largest): **0.6739** (flagged, below the 0.80 rule of thumb).

**Honest interpretation (rewrite in your own words):** [State plainly which city has the highest and lowest selection rate and whether that gap tracks a real difference in cancellation behaviour (compare selection rate with each city's actual cancellation rate) or looks like the model treating equally-risky orders differently by city. Note that a small demographic parity difference does not guarantee fairness if the underlying true cancellation rates genuinely differ by city: forcing equal selection rates across cities with different true risk would itself be a trade-off (it would lower precision in high-risk cities and lower recall in low-risk ones).]

**One mitigation and its trade-off:** [for example: apply a city-specific threshold chosen so each city's selection rate is closer to the overall rate, rather than one global threshold; trade-off: this raises the false-positive rate in some cities to equalise selection rate, which means more unnecessary confirmation calls there, and it requires justifying to customers why the same risk score leads to different actions in different cities.]

## Task 6(iv): human oversight

Bands are derived from the Part B Stage 2 cost sweep: the chosen cost-optimal threshold (0.10) is where action begins; a second, higher band (0.30) escalates from an automated message to a human phone call.

| Risk band | Action | Orders per 1,000 | Cost implication |
|---|---|---|---|
| [0.00, 0.10) | no action | 820.2 | expected cost if left unflagged: about 3210.7 INR per 1,000 orders in missed cancellations |
| [0.10, 0.30) | proactive confirmation message | 144.6 | a message costs about 15 INR each if the order was not actually going to cancel |
| [0.30, 1.01) | human support call | 35.1 | a call is more costly per order than a message, reserved for the highest-risk band |
