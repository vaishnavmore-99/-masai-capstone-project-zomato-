"""Part E, task 6: Responsible AI (fairness, privacy, oversight).  Run from the repo root:
    python scripts/partE_responsible_ai.py
Appends to reports/partE_serving_and_responsible_ai.md. Model cards and docs/decisions.md are
separate, mostly-written files (see the accompanying docs/*.md files).
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root
import src.features  # noqa: E402,F401  (saved pipeline refers to src.features.build_features)

REPORT_PATH = "reports/partE_serving_and_responsible_ai.md"
RAW_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
           "weather", "payment_mode", "promo_used", "rider_load"]
report = []


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


# ============================================================ (i) FAIRNESS
cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", encoding="utf-8") as fh:
    threshold = json.load(fh)["threshold"]

test = pd.read_csv("data/test.csv")
X = test[RAW_COLS]
y = test["cancelled"].to_numpy()
proba = cancel_pipeline.predict_proba(X)[:, 1]
pred_flag = (proba >= threshold).astype(int)

fair_rows = []
for city, idx in test.groupby("city").groups.items():
    idx = idx.to_numpy()
    yt, ft = y[idx], pred_flag[idx]
    n = len(idx)
    selection_rate = float(ft.mean())
    tp = int(((ft == 1) & (yt == 1)).sum())
    fn = int(((ft == 0) & (yt == 1)).sum())
    fp = int(((ft == 1) & (yt == 0)).sum())
    tn = int(((ft == 0) & (yt == 0)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    fair_rows.append({"city": city, "n": n, "selection_rate": selection_rate,
                      "tpr": tpr, "fpr": fpr, "precision": precision})

sel_rates = [r["selection_rate"] for r in fair_rows]
tprs = [r["tpr"] for r in fair_rows]
dpd = max(sel_rates) - min(sel_rates)
eod = max(tprs) - min(tprs)
sel_ratio = min(sel_rates) / max(sel_rates) if max(sel_rates) else float("nan")
ratio_flagged = sel_ratio < 0.80

print(f"{'city':<12} {'n':>6} {'sel.rate':>9} {'TPR':>7} {'FPR':>7} {'precision':>10}")
for r in fair_rows:
    print(f"{r['city']:<12} {r['n']:>6} {r['selection_rate']:>9.4f} {r['tpr']:>7.4f} "
          f"{r['fpr']:>7.4f} {r['precision']:>10.4f}")
print(f"\nDemographic parity difference (max - min selection rate): {dpd:.4f}")
print(f"Equal-opportunity difference (max - min TPR): {eod:.4f}")
print(f"Selection ratio (min / max selection rate): {sel_ratio:.4f} "
      f"({'FLAGGED: below 0.80' if ratio_flagged else 'not flagged: at least 0.80'})")

report += [
    "# Part E: serving, MLOps and responsible AI\n",
    "## Task 6(i): fairness\n",
    f"At the chosen cancel-risk threshold ({threshold:.2f}), per city on the test set:\n",
] + md_table(["City", "Orders", "Selection rate", "TPR", "FPR", "Precision"],
             [(r["city"], r["n"], f"{r['selection_rate']:.4f}", f"{r['tpr']:.4f}",
               f"{r['fpr']:.4f}", f"{r['precision']:.4f}") for r in fair_rows]) + [
    "",
    f"- **Demographic parity difference** (largest minus smallest selection rate across cities): "
    f"**{dpd:.4f}**.",
    f"- **Equal-opportunity difference** (largest minus smallest true-positive rate): **{eod:.4f}**.",
    f"- **Selection ratio** (smallest selection rate divided by largest): **{sel_ratio:.4f}** "
    f"({'flagged, below the 0.80 rule of thumb' if ratio_flagged else 'not flagged (at least 0.80)'}).\n",
    "**Honest interpretation (rewrite in your own words):** [State plainly which city has the "
    "highest and lowest selection rate and whether that gap tracks a real difference in "
    "cancellation behaviour (compare selection rate with each city's actual cancellation rate) or "
    "looks like the model treating equally-risky orders differently by city. Note that a small "
    "demographic parity difference does not guarantee fairness if the underlying true "
    "cancellation rates genuinely differ by city: forcing equal selection rates across cities "
    "with different true risk would itself be a trade-off (it would lower precision in "
    "high-risk cities and lower recall in low-risk ones).]\n",
    "**One mitigation and its trade-off:** [for example: apply a city-specific threshold chosen "
    "so each city's selection rate is closer to the overall rate, rather than one global "
    "threshold; trade-off: this raises the false-positive rate in some cities to equalise "
    "selection rate, which means more unnecessary confirmation calls there, and it requires "
    "justifying to customers why the same risk score leads to different actions in different "
    "cities.]\n",
]

# ============================================================ (iv) HUMAN OVERSIGHT
COST_FN, COST_FP = 120, 15
BAND_EDGES = [(0.0, threshold, "no action"),
              (threshold, 0.30, "proactive confirmation message"),
              (0.30, 1.01, "human support call")]

n_test = len(proba)
oversight_rows = []
for lo, hi, action in BAND_EDGES:
    in_band = (proba >= lo) & (proba < hi)
    count = int(in_band.sum())
    per_1000 = count / n_test * 1000
    cancelled_in_band = int(y[in_band].sum())
    fn_cost_if_no_action = (cancelled_in_band - 0) * COST_FN if action == "no action" else 0
    note = ("expected cost if left unflagged: about "
            f"{fn_cost_if_no_action / n_test * 1000:.1f} INR per 1,000 orders in missed "
            "cancellations" if action == "no action" else
            f"a message costs about {COST_FP} INR each if the order was not actually going to "
            "cancel" if action == "proactive confirmation message" else
            "a call is more costly per order than a message, reserved for the highest-risk band")
    oversight_rows.append((f"[{lo:.2f}, {hi:.2f})", action, round(per_1000, 1), note))
    print(f"[{lo:.2f}, {hi:.2f})  {action:<30} {per_1000:>7.1f} per 1,000 orders   {note}")

report += [
    "## Task 6(iv): human oversight\n",
    f"Bands are derived from the Part B Stage 2 cost sweep: the chosen cost-optimal threshold "
    f"({threshold:.2f}) is where action begins; a second, higher band (0.30) escalates from an "
    "automated message to a human phone call.\n",
    "| Risk band | Action | Orders per 1,000 | Cost implication |",
    "|---|---|---|---|",
] + [f"| {band} | {action} | {per_1000} | {note} |" for band, action, per_1000, note in oversight_rows] + [""]

with open(REPORT_PATH, "a", encoding="utf-8") as fh:
    fh.write("\n".join(report))
print(f"\nwritten (appended): {REPORT_PATH}")