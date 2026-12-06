# Part B, Stage 2: cancellation-risk classifier

## Task 9: framing and imbalance diagnostics

**Positive class:** `cancelled == 1`, an order that is cancelled before it is delivered. The aim is to flag likely cancellations at order time so operations can confirm them.

| Set | Orders | Not cancelled | Cancelled | Positive rate |
|---|---|---|---|---|
| Training | 9,568 | 8,942 | 626 | 6.54% |
| Test | 2,392 | 2,235 | 157 | 6.56% |

- Accuracy of a "never cancelled" dummy classifier on the test set: **0.9344**.
- Precision-recall AUC of a no-skill classifier (equal to the positive rate): **0.0656**.

**Why accuracy and ROC-AUC are poor headline metrics here (two sentences, rewrite in your own words):** [A model that never flags anything already scores 93.4% accuracy, so accuracy hides whether any cancellation is found. ROC-AUC uses the huge number of true negatives and can look excellent even when many flagged orders are false alarms; precision-recall AUC focuses on the rare positive class, which is the one the business cares about.]

## Task 10: leakage audit with evidence

A plain logistic regression trained on the two suspicious columns gives these test ROC-AUC values (a reporting figure only):

| Features | Test ROC-AUC |
|---|---|
| `refund_issued` and `delivery_time_min` | 0.9975 |
| `refund_issued` alone | 0.9944 |
| `delivery_time_min` alone | 0.7275 |

Both columns are unavailable when the cancellation prediction is needed (at order time), so they are removed and the leak-free feature set from Stage 1 is used for everything that follows.

**Updated leakage register:**

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Row identifier. |
| customer_id | Excluded | Identifier; no customer attributes are joined. |
| restaurant_id | Excluded as raw id | Replaced by `restaurant_freq` and the joined restaurant attributes. |
| order_ts | Excluded as raw timestamp | Replaced by `is_peak`, `hour_sin`, `hour_cos`. |
| cancelled | Excluded (target) | This is the quantity being predicted. |
| refund_issued | Excluded (new in Stage 2) | A refund is issued BECAUSE the order was cancelled, so it only exists after the outcome. The demonstration below shows it nearly gives the answer away. |
| delivery_time_min | Excluded (new in Stage 2) | The delivery time is only known after the order has been delivered; it is the Stage 1 target, not an order-time input. |
| prep_time_min | Excluded (same decision as Stage 1) | The realised kitchen time is not known at order time; the restaurant's average prep time (`avg_prep_min`) is used instead. |
| rider_load | Kept (same decision as Stage 1) | Known at dispatch: the platform's own count of orders the rider already carries. |
