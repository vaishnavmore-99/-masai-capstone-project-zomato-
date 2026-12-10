# Part D: support assistant

**Language model used for this run:** deterministic stub (keyword rules; no language model was loaded).

## Task 1: prompt-engineered ticket triage

Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, each contain a role (ticket triage assistant), the task, the six allowed labels, the constraint of exactly one label and the required output format (JSON with one key, `category`). The few-shot prompt adds six worked examples, one per category. Their ticket texts were compared as strings with the 100 evaluation tickets and an assertion confirms that none occurs there (ticket ids are irrelevant because the 600 tickets share only 172 distinct texts).

`classify_ticket(text, prompt)` decodes greedily (`do_sample=False`, no temperature), parses the JSON, validates that the label is one of the six, and counts an unparsable or invalid output as an error. Evaluation uses exactly the 100 tickets from `tickets.sample(100, random_state=42)`.

### zero-shot prompt

Accuracy **100.00%**; invalid-output rate **0%** (0 of 100 outputs unparsable or not one of the six labels, counted as errors).

| Class | Precision | Recall | Tickets |
|---|---|---|---|
| delivery_delay | 1.000 | 1.000 | 18 |
| refund | 1.000 | 1.000 | 13 |
| wrong_item | 1.000 | 1.000 | 18 |
| payment_failure | 1.000 | 1.000 | 23 |
| food_quality | 1.000 | 1.000 | 15 |
| account | 1.000 | 1.000 | 13 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### few-shot prompt

Accuracy **100.00%**; invalid-output rate **0%** (0 of 100 outputs unparsable or not one of the six labels, counted as errors).

| Class | Precision | Recall | Tickets |
|---|---|---|---|
| delivery_delay | 1.000 | 1.000 | 18 |
| refund | 1.000 | 1.000 | 13 |
| wrong_item | 1.000 | 1.000 | 18 |
| payment_failure | 1.000 | 1.000 | 23 |
| food_quality | 1.000 | 1.000 | 15 |
| account | 1.000 | 1.000 | 13 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

**What the few-shot examples changed (one paragraph, rewrite in your own words):** [Draft: the few-shot prompt changed accuracy by +0.0% and the number of invalid outputs by +0. The stub ignores the prompt examples, so both prompts give identical results; run with the real model to see the effect of the examples.]
