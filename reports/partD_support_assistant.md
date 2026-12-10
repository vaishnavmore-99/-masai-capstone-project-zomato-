# Part D: support assistant

**Language model used for this run:** Qwen/Qwen2.5-0.5B-Instruct.

## Task 1: prompt-engineered ticket triage

Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, each contain a role (ticket triage assistant), the task, the six allowed labels, the constraint of exactly one label and the required output format (JSON with one key, `category`). The few-shot prompt adds six worked examples, one per category. Their ticket texts were compared as strings with the 100 evaluation tickets and an assertion confirms that none occurs there (ticket ids are irrelevant because the 600 tickets share only 172 distinct texts).

`classify_ticket(text, prompt)` decodes greedily (`do_sample=False`, no temperature), parses the JSON, validates that the label is one of the six, and counts an unparsable or invalid output as an error. Evaluation uses exactly the 100 tickets from `tickets.sample(100, random_state=42)`.

### zero-shot prompt

Accuracy **67.00%**; invalid-output rate **0%** (0 of 100 outputs unparsable or not one of the six labels, counted as errors).

| Class | Precision | Recall | Tickets |
|---|---|---|---|
| delivery_delay | 0.581 | 1.000 | 18 |
| refund | 0.000 | 0.000 | 13 |
| wrong_item | 0.867 | 0.722 | 18 |
| payment_failure | 0.500 | 0.783 | 23 |
| food_quality | 1.000 | 0.867 | 15 |
| account | 1.000 | 0.385 | 13 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 0 | 0 | 13 | 0 | 0 |
| wrong_item | 5 | 0 | 13 | 0 | 0 | 0 |
| payment_failure | 5 | 0 | 0 | 18 | 0 | 0 |
| food_quality | 0 | 0 | 2 | 0 | 13 | 0 |
| account | 3 | 0 | 0 | 5 | 0 | 5 |

### few-shot prompt

Accuracy **87.00%**; invalid-output rate **0%** (0 of 100 outputs unparsable or not one of the six labels, counted as errors).

| Class | Precision | Recall | Tickets |
|---|---|---|---|
| delivery_delay | 1.000 | 0.611 | 18 |
| refund | 1.000 | 0.692 | 13 |
| wrong_item | 0.692 | 1.000 | 18 |
| payment_failure | 0.846 | 0.957 | 23 |
| food_quality | 1.000 | 0.933 | 15 |
| account | 0.929 | 1.000 | 13 |

Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 11 | 0 | 7 | 0 | 0 | 0 |
| refund | 0 | 9 | 0 | 4 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 22 | 0 | 1 |
| food_quality | 0 | 0 | 1 | 0 | 14 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

**What the few-shot examples changed (one paragraph, rewrite in your own words):** [Draft: the few-shot prompt changed accuracy by +20.0% and the number of invalid outputs by +0. Describe which classes improved or got worse in the confusion matrices and whether the examples made the output format more reliable.]
