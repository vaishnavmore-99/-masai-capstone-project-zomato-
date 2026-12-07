"""Part B, Stage 2: cancellation-risk classifier.  Run from the repo root:
    python scripts/partB_cancel_risk.py
Built step by step.  Step 1 = tasks 9 and 10.
RULE (same as Stage 1): the test set is only used to REPORT figures, never to choose a model,
a setting, a feature or a threshold.
"""
import hashlib
import json
import os
import sys

import joblib
import shap
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root
from src.features import build_features, make_pipeline, make_preprocessor  # noqa: E402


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

# ------------------------------------------------------------- TASK 11
# Leak-free features come from src/features.py (refund_issued, delivery_time_min, prep_time_min
# are not in its feature lists). drop="first" encoding is used for the logistic regression.
freq_counts = train["restaurant_id"].value_counts().to_dict()
X_train, X_test = train.drop(columns=[TARGET]), test.drop(columns=[TARGET])


def by_hand(tn, fp, fn, tp):
    """Precision, recall and F1 computed straight from the confusion-matrix cells."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


lr_results = []                                   # one row per logistic regression variant
for label, weight in [("Logistic regression, default", None),
                      ("Logistic regression, class weights", "balanced")]:
    model = make_pipeline(LogisticRegression(max_iter=1000, class_weight=weight),
                          freq_counts, linear=True).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]     # predicted probability of cancellation
    pred = model.predict(X_test)                  # class prediction (threshold 0.5)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())

    p_hand, r_hand, f_hand = by_hand(tn, fp, fn, tp)
    assert np.isclose(p_hand, precision_score(y_test, pred, zero_division=0)), "precision differs"
    assert np.isclose(r_hand, recall_score(y_test, pred, zero_division=0)), "recall differs"
    assert np.isclose(f_hand, f1_score(y_test, pred, zero_division=0)), "F1 differs"

    pr_auc = float(average_precision_score(y_test, proba))
    lr_results.append((label, tn, fp, fn, tp, p_hand, r_hand, f_hand, pr_auc, proba, pred))
    print(f"{label}: TN={tn} FP={fp} FN={fn} TP={tp}  precision={p_hand:.4f}  recall={r_hand:.4f}  "
          f"F1={f_hand:.4f}  PR-AUC={pr_auc:.4f}   (hand-computed values equal the library values)")

# Class predictions vs predicted probabilities: five test orders spread across the risk range
# (the order whose probability is closest to each target value).
_, _, _, _, _, _, _, _, _, proba_def, pred_def = lr_results[0]
top5 = [int(np.argmin(np.abs(proba_def - t))) for t in [0.80, 0.55, 0.40, 0.20, 0.05]]
print("Five test orders across the risk range (default model): probability, class at 0.5, actual")
for i in top5:
    print(f"  order {test['order_id'].iloc[i]}: p = {proba_def[i]:.3f}  predicted class = "
          f"{int(pred_def[i])}  actual = {int(y_test.iloc[i])}")

report += [
    "## Task 11: logistic regression at the default 0.5 threshold\n",
    "Features: the leak-free Stage 1 set with `drop=\"first\"` one-hot encoding. Figures are on the "
    "test set and are reporting figures only; nothing is chosen from them.\n",
    "| Model | TN | FP | FN | TP | Precision | Recall | F1 | PR-AUC |",
    "|---|---|---|---|---|---|---|---|---|",
] + [f"| {l} | {tn} | {fp} | {fn} | {tp} | {p:.4f} | {r:.4f} | {f:.4f} | {a:.4f} |"
     for l, tn, fp, fn, tp, p, r, f, a, _, _ in lr_results] + [
    "",
    "Precision, recall and F1 were also computed by hand from the confusion-matrix cells "
    "(precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R)); an assertion "
    "confirms they equal the library values.\n",
    "**Class predictions versus predicted probabilities (five test orders across the risk range, default model):**\n",
    "| Order | Predicted probability | Predicted class at 0.5 | Actual |",
    "|---|---|---|---|",
] + [f"| {test['order_id'].iloc[i]} | {proba_def[i]:.3f} | {int(pred_def[i])} | {int(y_test.iloc[i])} |"
     for i in top5] + [
    "",
    "[Write in your own words: a probability is a graded risk score, while the class prediction "
    "throws that information away at one cut-off. With rare cancellations the default model rarely "
    "reaches 0.5, so it says \"not cancelled\" even for orders it considers fairly risky, which "
    "explains its low recall. Class weights trade precision for recall.]\n",
]

# ------------------------------------------------------------- TASK 12
# Five approaches, compared with stratified 5-fold CV on the TRAINING set. Every approach uses
# the SAME folds. Oversampling happens only INSIDE each training fold (imblearn Pipeline).
freq_counts = train["restaurant_id"].value_counts().to_dict()
X_train, X_test = train.drop(columns=[TARGET]), test.drop(columns=[TARGET])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()

smote_pipe = ImbPipeline([                                       # (c) SMOTE only on training folds
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(linear=True)),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=1000)),
])
approaches = {
    "(a) Logistic regression, default":
        make_pipeline(LogisticRegression(max_iter=1000), freq_counts, linear=True),
    "(b) Logistic regression, class weights":
        make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq_counts, linear=True),
    "(c) Logistic regression + SMOTE": smote_pipe,
    "(d) Random forest, class weights":
        make_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                             n_jobs=-1, random_state=42), freq_counts, linear=False),
    "(e) XGBoost, scale_pos_weight":
        make_pipeline(XGBClassifier(scale_pos_weight=neg_pos_ratio, n_estimators=200, max_depth=3,
                                    learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                    eval_metric="logloss", random_state=42, n_jobs=-1),
                      freq_counts, linear=False),
}
scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc",
           "precision": make_scorer(precision_score, zero_division=0),
           "recall": make_scorer(recall_score, zero_division=0),
           "f1": make_scorer(f1_score, zero_division=0)}

cmp_rows = []
for name, pipe in approaches.items():
    cv = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring)
    row = {"approach": name}
    for m in scoring:
        row[m] = float(cv[f"test_{m}"].mean())
    row["pr_auc_std"] = float(cv["test_pr_auc"].std())
    cmp_rows.append(row)

print("Stratified 5-fold CV on the training set (mean over folds):")
print(f"{'approach':<42} {'PR-AUC':>7} {'ROC-AUC':>8} {'prec':>6} {'recall':>7} {'F1':>6} {'PR std':>7}")
for r in cmp_rows:
    print(f"{r['approach']:<42} {r['pr_auc']:>7.4f} {r['roc_auc']:>8.4f} {r['precision']:>6.3f} "
          f"{r['recall']:>7.3f} {r['f1']:>6.3f} {r['pr_auc_std']:>7.4f}")

ranked = sorted(cmp_rows, key=lambda r: -r["pr_auc"])
best, second = ranked[0], ranked[1]
gap = best["pr_auc"] - second["pr_auc"]
near_tie = gap < best["pr_auc_std"]
best_name = best["approach"]
best_pipe = approaches[best_name]
print(f"Best by mean CV PR-AUC: {best_name} ({best['pr_auc']:.4f}). Runner-up: {second['approach']} "
      f"({second['pr_auc']:.4f}); gap = {gap:.4f}, fold std of best = {best['pr_auc_std']:.4f} "
      f"-> {'NEAR-TIE' if near_tie else 'clear difference'}")

report += [
    "## Task 12: five approaches with stratified cross-validation\n",
    "Stratified 5-fold CV on the training set (`shuffle=True`, `random_state=42`), identical folds "
    "for every approach. SMOTE is applied only inside each training fold through an "
    "`imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled. "
    "The XGBoost classifier uses `scale_pos_weight` = negatives / positives = "
    f"{neg_pos_ratio:.2f}.\n",
    "| Approach | PR-AUC | ROC-AUC | Precision | Recall | F1 | PR-AUC fold std |",
    "|---|---|---|---|---|---|---|",
] + [f"| {r['approach']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['precision']:.3f} | "
     f"{r['recall']:.3f} | {r['f1']:.3f} | {r['pr_auc_std']:.4f} |" for r in cmp_rows] + [
    "",
    f"**Chosen by the stated criterion (highest mean cross-validated PR-AUC):** {best_name}. "
    f"The runner-up is {second['approach']}; the gap is {gap:.4f} against a fold standard deviation "
    f"of {best['pr_auc_std']:.4f}, so this is "
    f"{'a near-tie (the difference is smaller than one fold standard deviation), but the best is still picked by the stated criterion' if near_tie else 'a clear difference'}.\n",
    "[Write in your own words: what the table shows about class weights and SMOTE compared with "
    "the plain model, and why precision and recall at 0.5 move while PR-AUC barely does.]\n",
]
     # ------------------------------------------------------------- TASK 13
# Decision tree (Gini): unpruned versus pruned. Pruning strength is chosen by stratified CV on
# the TRAINING set (PR-AUC); the test set is only used to report the final numbers.
def new_tree(**kw):
    return make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=42, **kw),
                         freq_counts, linear=False)


def pr_auc_of(model, X, y):
    return float(average_precision_score(y, model.predict_proba(X)[:, 1]))


full_tree = new_tree().fit(X_train, y_train)                     # no depth limit
tree_search = GridSearchCV(new_tree(), {"model__max_depth": [2, 3, 4],
                                        "model__min_samples_leaf": [20, 50, 100, 200]},
                           cv=skf, scoring="average_precision", refit=False).fit(X_train, y_train)
best_depth = tree_search.best_params_["model__max_depth"]
best_leaf = tree_search.best_params_["model__min_samples_leaf"]
pruned_tree = new_tree(max_depth=best_depth, min_samples_leaf=best_leaf).fit(X_train, y_train)

tree_rows = []
for label, mdl in [("Unpruned tree (no depth limit)", full_tree),
                   (f"Pruned tree (max_depth={best_depth}, min_samples_leaf={best_leaf})", pruned_tree)]:
    dt = mdl.named_steps["model"]
    tr, te = pr_auc_of(mdl, X_train, y_train), pr_auc_of(mdl, X_test, y_test)
    tree_rows.append((label, dt.get_depth(), dt.get_n_leaves(), tr, te, tr - te))
    print(f"{label}: depth={dt.get_depth()} leaves={dt.get_n_leaves()}  train PR-AUC={tr:.4f}  "
          f"test PR-AUC={te:.4f}  gap={tr - te:.4f}")

# Gini impurity of the root node, by hand: 1 - sum of squared class proportions.
p1 = float(y_train.mean())
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(full_tree.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9, "hand-computed root Gini differs from the library"
print(f"Root Gini by hand = {gini_hand:.10f}; library = {gini_lib:.10f}; difference "
      f"{abs(gini_hand - gini_lib):.2e} (< 1e-9)")

names_tree = [n.split("__", 1)[1] for n in pruned_tree.named_steps["prep"].get_feature_names_out()]
rules = export_text(pruned_tree.named_steps["model"], feature_names=names_tree, max_depth=4)
print("Pruned tree rules (depth <= 4):")
print(rules)

report += [
    "## Task 13: interpretable tree and pruning\n",
    f"The pruning strength was chosen by stratified 5-fold CV on the training set (PR-AUC) over "
    f"`max_depth` in [2, 3, 4] and `min_samples_leaf` in [20, 50, 100, 200]; the best was "
    f"`max_depth={best_depth}`, `min_samples_leaf={best_leaf}`.\n",
    "| Tree | Depth | Leaves | Train PR-AUC | Test PR-AUC | Train minus test |",
    "|---|---|---|---|---|---|",
] + [f"| {l} | {d} | {n} | {a:.4f} | {b:.4f} | {g:.4f} |" for l, d, n, a, b, g in tree_rows] + [
    "",
    f"**Root Gini impurity by hand:** 1 - (p0^2 + p1^2) with p1 = {p1:.6f} gives {gini_hand:.10f}; "
    f"the library reports {gini_lib:.10f}, and an assertion confirms they agree within 1e-9.\n",
    "[Write in your own words: how the train-test gap changed after pruning and why an unpruned "
    "tree memorises the training data.]\n",
    "**Pruned tree rules (text, depth at most 4):**\n",
    "```",
    rules.rstrip(),
    "```\n",
]
# ------------------------------------------------------------- TASK 14
# Threshold chosen by BUSINESS COST, using out-of-fold probabilities on the TRAINING set only.
# Cost = 120 INR per missed cancellation (FN) + 15 INR per unnecessary confirmation call (FP).
oof_proba = cross_val_predict(best_pipe, X_train, y_train, cv=skf, method="predict_proba")[:, 1]


def cost_per_1000(y_true, flagged):
    y_true, flagged = np.asarray(y_true), np.asarray(flagged)
    fn = int(np.sum((y_true == 1) & (~flagged)))
    fp = int(np.sum((y_true == 0) & flagged))
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000, fn, fp


thresholds = np.round(np.arange(5, 96) / 100, 2)                 # 0.05, 0.06, ..., 0.95
sweep = [(float(t), cost_per_1000(y_train, oof_proba >= t)[0]) for t in thresholds]
best_t, best_cost = min(sweep, key=lambda r: r[1])               # lowest expected cost
cost_at_05 = next(c for t, c in sweep if t == 0.5)
print(f"Chosen model: {best_name}")
print(f"Cost sweep 0.05-0.95 on out-of-fold training predictions: lowest cost {best_cost:.1f} INR "
      f"per 1,000 orders at threshold {best_t:.2f} (at 0.5: {cost_at_05:.1f}). "
      f"Theory for calibrated probabilities: {COST_FP}/({COST_FP}+{COST_FN}) = "
      f"{COST_FP / (COST_FP + COST_FN):.3f}")

# Fit the chosen approach on the whole training set; apply the FIXED threshold to the test set.
final_cancel_pipe = clone(best_pipe).fit(X_train, y_train)
test_proba = final_cancel_pipe.predict_proba(X_test)[:, 1]
test_rows = []
for label, t in [(f"Chosen threshold {best_t:.2f}", best_t), ("Default threshold 0.50", 0.5)]:
    flagged = test_proba >= t
    cost, fn, fp = cost_per_1000(y_test, flagged)
    tp = int(np.sum((y_test.to_numpy() == 1) & flagged))
    tn = int(len(y_test) - tp - fn - fp)
    prec, rec, _ = by_hand(tn, fp, fn, tp)
    test_rows.append((label, tn, fp, fn, tp, prec, rec, cost))
    print(f"Test set, {label}: cost = {cost:.1f} INR per 1,000 orders  precision = {prec:.4f}  "
          f"recall = {rec:.4f}  confusion matrix [[TN={tn} FP={fp}] [FN={fn} TP={tp}]]")

os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w", encoding="utf-8") as fh:
    json.dump({"threshold": best_t, "model": best_name,
               "selected_on": "out-of-fold predictions on the training set",
               "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
               "oof_cost_inr_per_1000_orders": round(best_cost, 2)}, fh, indent=2)
print("saved: models/cancel_threshold.json")

report += [
    "## Task 14: threshold tuning by business cost\n",
    f"Business costs: a missed cancellation (false negative) costs INR {COST_FN}; a flag on an order "
    f"that would have been completed (false positive) costs INR {COST_FP}. Chosen model: "
    f"**{best_name}**. Thresholds from 0.05 to 0.95 in steps of 0.01 were swept on the "
    "**out-of-fold** predictions of the training set; the test set played no part in choosing.\n",
    f"- Lowest expected cost: **INR {best_cost:.1f} per 1,000 orders at threshold {best_t:.2f}** "
    f"(INR {cost_at_05:.1f} at 0.50).",
    f"- For well-calibrated probabilities the break-even rule is flag when p > "
    f"{COST_FP}/({COST_FP}+{COST_FN}) = {COST_FP / (COST_FP + COST_FN):.3f}.\n",
    "**Fixed threshold applied to the test set:**\n",
    "| Threshold | TN | FP | FN | TP | Precision | Recall | Cost (INR per 1,000 orders) |",
    "|---|---|---|---|---|---|---|---|",
] + [f"| {l} | {tn} | {fp} | {fn} | {tp} | {p:.4f} | {r:.4f} | {c:.1f} |"
     for l, tn, fp, fn, tp, p, r, c in test_rows] + [
    "",
    "The threshold is saved in `models/cancel_threshold.json`.\n",
    "[Write in your own words: why the cost-optimal threshold is far below 0.5 and what the "
    "business trades off by lowering it.]\n",
]
     # ------------------------------------------------------------- TASK 15
# SHAP explanations for the tree-based candidate (XGBoost was not the best approach, so it is
# fitted here for this task). Preprocessing is fitted on the TRAINING set only.
prep_only = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(linear=False)),
])
Xtr_t = prep_only.fit_transform(X_train)
Xte_t = prep_only.transform(X_test)
shap_names = [n.split("__", 1)[1] for n in prep_only.named_steps["prep"].get_feature_names_out()]

xgb_shap = XGBClassifier(scale_pos_weight=neg_pos_ratio, n_estimators=200, max_depth=3,
                         learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", random_state=42, n_jobs=-1).fit(Xtr_t, y_train)
explainer = shap.TreeExplainer(xgb_shap)
sv = np.asarray(explainer.shap_values(Xte_t))                         # (orders, features), log-odds
base_value = float(np.ravel(explainer.expected_value)[0])
raw_margin = xgb_shap.predict(Xte_t, output_margin=True)             # log-odds, NOT a probability
proba_x = xgb_shap.predict_proba(Xte_t)[:, 1]

mean_abs = np.abs(sv).mean(axis=0)
top5_global = np.argsort(-mean_abs)[:5]
print("Global SHAP importance (mean |SHAP|, five largest): " +
      ", ".join(f"{shap_names[j]} ({mean_abs[j]:.3f})" for j in top5_global))

typical_risk = 1 / (1 + np.exp(-base_value))
picks = [("highest predicted risk", int(np.argmax(proba_x))),
         ("near the median", int(np.argmin(np.abs(proba_x - np.median(proba_x))))),
         ("lowest predicted risk", int(np.argmin(proba_x)))]
shap_rows, shap_sentences = [], []
for label, i in picks:
    # Additivity: base value + sum of SHAP values must equal the raw model output (log-odds).
    assert abs(base_value + sv[i].sum() - raw_margin[i]) < 1e-4, f"SHAP additivity fails for {label}"
    top3 = np.argsort(-np.abs(sv[i]))[:3]
    contribs = [(shap_names[j], float(sv[i][j])) for j in top3]
    shap_rows.append((label, int(test["order_id"].iloc[i]), float(proba_x[i]), float(raw_margin[i]), contribs))
    print(f"SHAP, {label} (order {test['order_id'].iloc[i]}): base value = {base_value:.4f}, "
          f"sum of SHAP = {sv[i].sum():+.4f}, raw output = {raw_margin[i]:.4f}  (additivity assertion passed)")
    print("   top 3: " + ", ".join(f"{n} {v:+.3f}" for n, v in contribs))
    reasons = ", ".join(f"{n} {'raises' if v > 0 else 'lowers'} the risk" for n, v in contribs)
    shap_sentences.append(        f"Order {test['order_id'].iloc[i]} ({label}): the model scores it {proba_x[i]:.0%} on its risk "
        f"scale (higher means more likely to cancel; the weighted model overstates absolute risk); "
        f"the main reasons are that {reasons}.")
report += [
    "## Task 15: SHAP explanation (XGBoost candidate)\n",
    "XGBoost was not the best approach by cross-validated PR-AUC, so it was fitted for this task on "
    "the training set; SHAP values come from `shap.TreeExplainer` on the test orders. SHAP values "
    "are in log-odds units.\n",
        f"**Base value (log-odds):** {base_value:.4f}. Because the model uses `scale_pos_weight` "
    f"(about {neg_pos_ratio:.1f}), its probabilities are inflated compared with the real "
    f"cancellation rate of {rate_tr:.1%}; read them as a risk ranking, not calibrated probabilities.\n",
    "**Global importance, five features with the highest mean absolute SHAP value:**\n",
    "| Feature | Mean absolute SHAP |",
    "|---|---|",
] + [f"| {shap_names[j]} | {mean_abs[j]:.4f} |" for j in top5_global] + [
    "",
    "**Three test orders** (base value + sum of SHAP values equals the raw log-odds output to within "
    "1e-4; asserted in the code):\n",
    "| Case | Order | Predicted risk | Raw output (log-odds) | Top three contributions |",
    "|---|---|---|---|---|",
] + [f"| {l} | {o} | {p:.1%} | {m:.4f} | " + "; ".join(f"{n} {v:+.3f}" for n, v in c) + " |"
     for l, o, p, m, c in shap_rows] + [
    "",
    "**One sentence per prediction, as an operations manager would read it "
    "(rewrite in your own words):**\n",
] + [f"- {t}" for t in shap_sentences] + [""]

# ------------------------------------------------------------- TASK 16
# Save the final fitted pipeline (build_features first) chosen in task 12 and fitted in task 14.
CANCEL_MODEL_PATH = "models/cancel_pipeline.joblib"
joblib.dump(final_cancel_pipe, CANCEL_MODEL_PATH, compress=3)
cancel_mb = os.path.getsize(CANCEL_MODEL_PATH) / (1024 * 1024)
assert cancel_mb < 25, f"model file is {cancel_mb:.1f} MB, limit is 25 MB"
with open(CANCEL_MODEL_PATH, "rb") as fh:
    cancel_hash = hashlib.sha256(fh.read()).hexdigest()

reloaded = joblib.load(CANCEL_MODEL_PATH)
five_rows = X_test.head(5)
assert np.allclose(reloaded.predict_proba(five_rows)[:, 1],
                   final_cancel_pipe.predict_proba(five_rows)[:, 1]), "reloaded model differs"
step_name, step_obj = reloaded.steps[0]
assert step_name == "features" and isinstance(step_obj, FunctionTransformer) \
    and "freq_counts" in step_obj.kw_args, "build_features must be the first pipeline step"
print(f"Saved {CANCEL_MODEL_PATH}: {cancel_mb:.3f} MB   SHA-256 = {cancel_hash}")
print("First step of the saved pipeline:", step_name, "(FunctionTransformer with freq_counts inside)")
print("Five test orders, predicted cancellation probability:",
      np.round(reloaded.predict_proba(five_rows)[:, 1], 3).tolist())

report += [
    "## Task 16: saved artefact\n",
    f"- **File:** `{CANCEL_MODEL_PATH}` (saved with `joblib.dump(..., compress=3)`), "
    f"{cancel_mb:.3f} MB (limit 25 MB).",
    f"- **SHA-256:** `{cancel_hash}`",
    f"- **Model inside:** {best_name}, fitted on the whole training set; `build_features` is the "
    "first pipeline step. Use it with the threshold in `models/cancel_threshold.json`.",
    "- **Security note:** a `.joblib` file is a pickle and can run code when loaded, so a model file "
    "must never be loaded from an untrusted source.\n",
]
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("written: reports/partB_cancel_risk.md")