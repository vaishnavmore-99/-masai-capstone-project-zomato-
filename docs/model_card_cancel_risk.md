# Model card: cancellation-risk model

## Intended use
Flag, at order time, orders that are at elevated risk of being cancelled before delivery, so
operations can proactively confirm them with the customer or restaurant. It is a decision-support
signal for operations, not an automatic order-blocking system, and it is not intended to be shown
directly to customers or used to deny service.

## Training data
The same Part A split as the ETA model (9,568 training orders, 2,392 test orders). The target is
`cancelled` (about 6.5% positive, a rare event). Leaky columns (`refund_issued`,
`delivery_time_min`) are excluded, since they are only known after the outcome; see the Part B
Stage 2 leakage register for the full reasoning.

## Metrics
- **Overall (test set):** chosen model (logistic regression, selected by cross-validated
  precision-recall AUC) test PR-AUC 0.3351, against a no-skill baseline of 0.0656 (the positive
  rate). At the cost-chosen decision threshold (0.10): recall 0.5924, precision 0.2163, cost
  5,324.0 INR per 1,000 orders, down from 7,167.6 INR per 1,000 orders at the default 0.50
  threshold.
- **By segment (fairness, task 6(i)):** selection rate, true-positive rate and false-positive
  rate per city are reported in the fairness table; see that table and its demographic parity
  and equal-opportunity differences before treating this model as equally reliable in every city.

## Limitations
- Cancellations are rare, so even a reasonably good model produces many false positives at a
  recall-favouring threshold; the chosen threshold deliberately accepts this, because a missed
  cancellation costs far more (INR 120) than a false alarm (INR 15).
- The model was not clearly better than a much simpler baseline: a small neural-network
  challenger (Part B, Stage 3) did not beat this logistic regression on cost or PR-AUC, which
  suggests the underlying cancellation process is close to linear in these features and more
  model complexity does not currently help.
- It has not been validated on a cancellation rate that differs substantially from the training
  rate (about 6.5%); a large shift (see the drift report) should trigger retraining, not
  continued use of the existing threshold.

## Ethical considerations
- The strongest features are distance, rider load, order value and cash-on-delivery payment;
  cash-on-delivery is a quasi-identifier for customers without easy access to digital payment,
  so a disproportionate flagging rate for that group deserves ongoing fairness monitoring, not a
  one-off check.
- A false positive leads to a proactive confirmation call, a mild inconvenience; a false
  negative leads to a wasted rider dispatch. These costs are not symmetric for the customer
  experience either, and that asymmetry (not just the business cost) should inform any future
  change to the threshold.