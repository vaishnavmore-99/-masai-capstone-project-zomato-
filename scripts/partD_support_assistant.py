"""Part D: support assistant (triage, retrieval, guardrails, evaluation).
Run from the repo root:   python scripts/partD_support_assistant.py
Built step by step.  Step 1 = task 1 (ticket triage).   Every random seed is 42.
The report is written when the script ends, so new blocks are simply added at the END.
"""
import atexit
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

from app.models import TRIAGE_LABELS, get_llm      # noqa: E402
from app.triage import classify_ticket, load_prompt  # noqa: E402

SEED = 42
REPORT_PATH = "reports/partD_support_assistant.md"
report = []


def write_report():
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report))
    print(f"written: {REPORT_PATH}")


atexit.register(write_report)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


llm = get_llm()
print(f"Language model in use: {llm.name}")
report += ["# Part D: support assistant\n",
           f"**Language model used for this run:** {llm.name}.\n"]

# ============================================================ TASK 1: prompt-engineered triage
tickets = pd.read_csv("data/tickets.csv")
eval_tickets = tickets.sample(100, random_state=SEED)                     # the 100 evaluation tickets
eval_texts = set(eval_tickets["text"])
print(f"Evaluation sample: {len(eval_tickets)} tickets, {len(eval_texts)} distinct texts")

zero_prompt = load_prompt("prompts/triage_zero_shot.txt")
few_prompt = load_prompt("prompts/triage_few_shot.txt")
for name, prompt in [("zero-shot", zero_prompt), ("few-shot", few_prompt)]:
    assert "{ticket}" in prompt and all(label in prompt for label in TRIAGE_LABELS), name
    # required elements: role, task, constraint (exactly one label) and the JSON output format
    assert "You are a" in prompt and "Task:" in prompt and "exactly one" in prompt, name
    assert "Output format" in prompt and '"category"' in prompt, name

# The six worked examples must not occur, as TEXT, in the evaluation sample (ticket ids do not matter).
examples = re.findall(r'^Ticket: "(.*)"\nAnswer: \{"category": "(\w+)"\}', few_prompt, flags=re.MULTILINE)
assert len(examples) == 6, f"expected 6 worked examples, found {len(examples)}"
assert sorted(label for _, label in examples) == sorted(TRIAGE_LABELS), "one example per category"
overlap = [text for text, _ in examples if text in eval_texts]
assert not overlap, f"few-shot example texts occur in the evaluation sample: {overlap}"
print("Few-shot example texts are disjoint from the evaluation sample (asserted); examples:")
for text, label in examples:
    print(f"   {label}: {text!r}")


def evaluate(prompt):
    preds, raws = [], []
    for text in eval_tickets["text"]:
        label, raw = classify_ticket(text, prompt, llm)
        preds.append(label)
        raws.append(raw)
    truth = eval_tickets["category"].tolist()
    invalid = sum(p is None for p in preds)                               # unparsable or invalid output
    accuracy = sum(p == t for p, t in zip(preds, truth)) / len(truth)     # invalid counts as wrong
    matrix = pd.DataFrame(0, index=TRIAGE_LABELS, columns=TRIAGE_LABELS)  # rows true, columns predicted
    for p, t in zip(preds, truth):
        if p is not None:
            matrix.loc[t, p] += 1
    per_class = []
    for c in TRIAGE_LABELS:
        tp = int(matrix.loc[c, c])
        predicted = int(matrix[c].sum())
        actual = sum(t == c for t in truth)                                # invalid outputs are misses
        per_class.append((c, tp / predicted if predicted else 0.0, tp / actual if actual else 0.0, actual))
    return dict(accuracy=accuracy, invalid=invalid, matrix=matrix, per_class=per_class, preds=preds)


results = {"zero-shot": evaluate(zero_prompt), "few-shot": evaluate(few_prompt)}
for name, res in results.items():
    print(f"{name}: accuracy {res['accuracy']:.2%}, invalid outputs {res['invalid']} "
          f"({res['invalid'] / 100:.0%})")
    print("   per-class precision / recall: " + ", ".join(
        f"{c} {p:.2f}/{r:.2f}" for c, p, r, _ in res["per_class"]))

report += [
    "## Task 1: prompt-engineered ticket triage\n",
    "Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, each contain "
    "a role (ticket triage assistant), the task, the six allowed labels, the constraint of exactly one "
    "label and the required output format (JSON with one key, `category`). The few-shot prompt adds six "
    "worked examples, one per category. Their ticket texts were compared as strings with the 100 "
    "evaluation tickets and an assertion confirms that none occurs there (ticket ids are irrelevant "
    "because the 600 tickets share only 172 distinct texts).\n",
    "`classify_ticket(text, prompt)` decodes greedily (`do_sample=False`, no temperature), parses the "
    "JSON, validates that the label is one of the six, and counts an unparsable or invalid output as an "
    "error. Evaluation uses exactly the 100 tickets from `tickets.sample(100, random_state=42)`.\n",
]
for name, res in results.items():
    report += [f"### {name} prompt\n",
               f"Accuracy **{res['accuracy']:.2%}**; invalid-output rate **{res['invalid'] / 100:.0%}** "
               f"({res['invalid']} of 100 outputs unparsable or not one of the six labels, counted as errors).\n"]
    report += md_table(["Class", "Precision", "Recall", "Tickets"],
                       [(c, f"{p:.3f}", f"{r:.3f}", n) for c, p, r, n in res["per_class"]]) + [""]
    report += ["Confusion matrix (rows = true class, columns = predicted class; invalid outputs are not "
               "in the matrix):\n"]
    report += md_table(["true \\ predicted"] + TRIAGE_LABELS,
                       [[c] + [int(res["matrix"].loc[c, p]) for p in TRIAGE_LABELS]
                        for c in TRIAGE_LABELS]) + [""]
d_acc = results["few-shot"]["accuracy"] - results["zero-shot"]["accuracy"]
d_inv = results["few-shot"]["invalid"] - results["zero-shot"]["invalid"]
report += [
    "**What the few-shot examples changed (one paragraph, rewrite in your own words):** [Draft: the "
    f"few-shot prompt changed accuracy by {d_acc:+.1%} and the number of invalid outputs by {d_inv:+d}. "
    + ("The stub ignores the prompt examples, so both prompts give identical results; run with the real "
       "model to see the effect of the examples." if llm.is_stub else
       "Describe which classes improved or got worse in the confusion matrices and whether the examples "
       "made the output format more reliable.") + "]\n",
]

