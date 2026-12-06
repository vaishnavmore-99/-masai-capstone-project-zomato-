"""Part B, Stage 2: cancellation-risk classifier.  Run from the repo root:
    python scripts/partB_cancel_risk.py
Built step by step.  Step 1 = tasks 9 and 10.
RULE (same as Stage 1): the test set is only used to REPORT figures, never to choose a model,
a setting, a feature or a threshold.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TARGET = "cancelled"
COST_FN, COST_FP = 120, 15          # INR: missed cancellation / unnecessary confirmation call

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET], test[TARGET]
report = []                          # lines of reports/partB_cancel_risk.md

# ------------------------------------------------------------- TASK 9
n_tr, n_te = len(train), len(test)
pos_tr, pos_te = int(y_train.sum()), int(y_test.sum())
rate_tr, rate_te = pos_tr / n_tr, pos_te / n_te

dummy = DummyClassifier(strategy="most_frequent").fit(train, y_train)    # "never cancelled"
dummy_acc = accuracy_score(y_test, dummy.predict(test))
no_skill_pr = average_precision_score(y_test, np.full(len(y_test), rate_te))   # = positive rate

print(f"Positive class = {TARGET} == 1 (order is cancelled)")
print(f"Train: {n_tr - pos_tr:,} not cancelled, {pos_tr:,} cancelled ({rate_tr:.2%})")
print(f"Test:  {n_te - pos_te:,} not cancelled, {pos_te:,} cancelled ({rate_te:.2%})")
print(f"'Never cancelled' dummy accuracy on test: {dummy_acc:.4f}")
print(f"No-skill precision-recall AUC (= test positive rate): {no_skill_pr:.4f}")

report += [
    "# Part B, Stage 2: cancellation-risk classifier\n",
    "## Task 9: framing and imbalance diagnostics\n",
    f"**Positive class:** `{TARGET} == 1`, an order that is cancelled before it is delivered. "
    "The aim is to flag likely cancellations at order time so operations can confirm them.\n",
    "| Set | Orders | Not cancelled | Cancelled | Positive rate |",
    "|---|---|---|---|---|",
    f"| Training | {n_tr:,} | {n_tr - pos_tr:,} | {pos_tr:,} | {rate_tr:.2%} |",
    f"| Test | {n_te:,} | {n_te - pos_te:,} | {pos_te:,} | {rate_te:.2%} |\n",
    f"- Accuracy of a \"never cancelled\" dummy classifier on the test set: **{dummy_acc:.4f}**.",
    f"- Precision-recall AUC of a no-skill classifier (equal to the positive rate): **{no_skill_pr:.4f}**.\n",
    "**Why accuracy and ROC-AUC are poor headline metrics here (two sentences, rewrite in your "
    f"own words):** [A model that never flags anything already scores {dummy_acc:.1%} accuracy, so "
    "accuracy hides whether any cancellation is found. ROC-AUC uses the huge number of true "
    "negatives and can look excellent even when many flagged orders are false alarms; precision-recall "
    "AUC focuses on the rare positive class, which is the one the business cares about.]\n",
]

# ------------------------------------------------------------- TASK 10
# Leakage demonstration: refund_issued and delivery_time_min are NOT known at order time.
leak_cols = ["refund_issued", "delivery_time_min"]


def leak_auc(cols):
    model = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])
    model.fit(train[cols], y_train)
    return float(roc_auc_score(y_test, model.predict_proba(test[cols])[:, 1]))


auc_both = leak_auc(leak_cols)
auc_refund = leak_auc(["refund_issued"])
auc_time = leak_auc(["delivery_time_min"])
print(f"Leakage demo, test ROC-AUC: both columns {auc_both:.4f}, refund_issued alone "
      f"{auc_refund:.4f}, delivery_time_min alone {auc_time:.4f}")

leakage2 = [
    ("order_id", "Excluded", "Row identifier."),
    ("customer_id", "Excluded", "Identifier; no customer attributes are joined."),
    ("restaurant_id", "Excluded as raw id", "Replaced by `restaurant_freq` and the joined restaurant attributes."),
    ("order_ts", "Excluded as raw timestamp", "Replaced by `is_peak`, `hour_sin`, `hour_cos`."),
    ("cancelled", "Excluded (target)", "This is the quantity being predicted."),
    ("refund_issued", "Excluded (new in Stage 2)", "A refund is issued BECAUSE the order was cancelled, so it only exists after the outcome. The demonstration below shows it nearly gives the answer away."),
    ("delivery_time_min", "Excluded (new in Stage 2)", "The delivery time is only known after the order has been delivered; it is the Stage 1 target, not an order-time input."),
    ("prep_time_min", "Excluded (same decision as Stage 1)", "The realised kitchen time is not known at order time; the restaurant's average prep time (`avg_prep_min`) is used instead."),
    ("rider_load", "Kept (same decision as Stage 1)", "Known at dispatch: the platform's own count of orders the rider already carries."),
]
report += [
    "## Task 10: leakage audit with evidence\n",
    "A plain logistic regression trained on the two suspicious columns gives these test ROC-AUC "
    "values (a reporting figure only):\n",
    "| Features | Test ROC-AUC |",
    "|---|---|",
    f"| `refund_issued` and `delivery_time_min` | {auc_both:.4f} |",
    f"| `refund_issued` alone | {auc_refund:.4f} |",
    f"| `delivery_time_min` alone | {auc_time:.4f} |\n",
    "Both columns are unavailable when the cancellation prediction is needed (at order time), so "
    "they are removed and the leak-free feature set from Stage 1 is used for everything that follows.\n",
    "**Updated leakage register:**\n",
    "| Column | Decision | Reason |",
    "|---|---|---|",
] + [f"| {c} | {d} | {r} |" for c, d, r in leakage2] + [""]

with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("written: reports/partB_cancel_risk.md")