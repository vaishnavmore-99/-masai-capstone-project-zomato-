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

## Task 11: logistic regression at the default 0.5 threshold

Features: the leak-free Stage 1 set with `drop="first"` one-hot encoding. Figures are on the test set and are reporting figures only; nothing is chosen from them.

| Model | TN | FP | FN | TP | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic regression, default | 2228 | 7 | 142 | 15 | 0.6818 | 0.0955 | 0.1676 | 0.3351 |
| Logistic regression, class weights | 1656 | 579 | 41 | 116 | 0.1669 | 0.7389 | 0.2723 | 0.3329 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells (precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R)); an assertion confirms they equal the library values.

**Class predictions versus predicted probabilities (five test orders across the risk range, default model):**

| Order | Predicted probability | Predicted class at 0.5 | Actual |
|---|---|---|---|
| 106784 | 0.783 | 1 | 1 |
| 103573 | 0.545 | 1 | 1 |
| 109992 | 0.401 | 0 | 1 |
| 108837 | 0.200 | 0 | 1 |
| 109405 | 0.050 | 0 | 0 |

[Write in your own words: a probability is a graded risk score, while the class prediction throws that information away at one cut-off. With rare cancellations the default model rarely reaches 0.5, so it says "not cancelled" even for orders it considers fairly risky, which explains its low recall. Class weights trade precision for recall.]

## Task 12: five approaches with stratified cross-validation

Stratified 5-fold CV on the training set (`shuffle=True`, `random_state=42`), identical folds for every approach. SMOTE is applied only inside each training fold through an `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled. The XGBoost classifier uses `scale_pos_weight` = negatives / positives = 14.28.

| Approach | PR-AUC | ROC-AUC | Precision | Recall | F1 | PR-AUC fold std |
|---|---|---|---|---|---|---|
| (a) Logistic regression, default | 0.2625 | 0.7798 | 0.512 | 0.053 | 0.095 | 0.0372 |
| (b) Logistic regression, class weights | 0.2528 | 0.7773 | 0.153 | 0.682 | 0.250 | 0.0342 |
| (c) Logistic regression + SMOTE | 0.2517 | 0.7737 | 0.153 | 0.682 | 0.249 | 0.0335 |
| (d) Random forest, class weights | 0.2543 | 0.7731 | 0.241 | 0.414 | 0.304 | 0.0392 |
| (e) XGBoost, scale_pos_weight | 0.2533 | 0.7725 | 0.175 | 0.580 | 0.268 | 0.0290 |

**Chosen by the stated criterion (highest mean cross-validated PR-AUC):** (a) Logistic regression, default. The runner-up is (d) Random forest, class weights; the gap is 0.0082 against a fold standard deviation of 0.0372, so this is a near-tie (the difference is smaller than one fold standard deviation), but the best is still picked by the stated criterion.

[Write in your own words: what the table shows about class weights and SMOTE compared with the plain model, and why precision and recall at 0.5 move while PR-AUC barely does.]

## Task 13: interpretable tree and pruning

The pruning strength was chosen by stratified 5-fold CV on the training set (PR-AUC) over `max_depth` in [2, 3, 4] and `min_samples_leaf` in [20, 50, 100, 200]; the best was `max_depth=4`, `min_samples_leaf=50`.

| Tree | Depth | Leaves | Train PR-AUC | Test PR-AUC | Train minus test |
|---|---|---|---|---|---|
| Unpruned tree (no depth limit) | 21 | 748 | 1.0000 | 0.0825 | 0.9175 |
| Pruned tree (max_depth=4, min_samples_leaf=50) | 4 | 14 | 0.2033 | 0.2041 | -0.0008 |

**Root Gini impurity by hand:** 1 - (p0^2 + p1^2) with p1 = 0.065426 gives 0.1222916096; the library reports 0.1222916096, and an assertion confirms they agree within 1e-9.

[Write in your own words: how the train-test gap changed after pruning and why an unpruned tree memorises the training data.]

**Pruned tree rules (text, depth at most 4):**

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## Task 14: threshold tuning by business cost

Business costs: a missed cancellation (false negative) costs INR 120; a flag on an order that would have been completed (false positive) costs INR 15. Chosen model: **(a) Logistic regression, default**. Thresholds from 0.05 to 0.95 in steps of 0.01 were swept on the **out-of-fold** predictions of the training set; the test set played no part in choosing.

- Lowest expected cost: **INR 5637.5 per 1,000 orders at threshold 0.10** (INR 7492.2 at 0.50).
- For well-calibrated probabilities the break-even rule is flag when p > 15/(15+120) = 0.111.

**Fixed threshold applied to the test set:**

| Threshold | TN | FP | FN | TP | Precision | Recall | Cost (INR per 1,000 orders) |
|---|---|---|---|---|---|---|---|
| Chosen threshold 0.10 | 1898 | 337 | 64 | 93 | 0.2163 | 0.5924 | 5324.0 |
| Default threshold 0.50 | 2228 | 7 | 142 | 15 | 0.6818 | 0.0955 | 7167.6 |

The threshold is saved in `models/cancel_threshold.json`.

[Write in your own words: why the cost-optimal threshold is far below 0.5 and what the business trades off by lowering it.]

## Task 15: SHAP explanation (XGBoost candidate)

XGBoost was not the best approach by cross-validated PR-AUC, so it was fitted for this task on the training set; SHAP values come from `shap.TreeExplainer` on the test orders. SHAP values are in log-odds units.

**Base value (log-odds):** 0.1674. Because the model uses `scale_pos_weight` (about 14.3), its probabilities are inflated compared with the real cancellation rate of 6.5%; read them as a risk ranking, not calibrated probabilities.

**Global importance, five features with the highest mean absolute SHAP value:**

| Feature | Mean absolute SHAP |
|---|---|
| rider_load | 0.5313 |
| distance_km | 0.4917 |
| order_value_inr | 0.4708 |
| payment_mode_cod | 0.4427 |
| promo_used | 0.2707 |

**Three test orders** (base value + sum of SHAP values equals the raw log-odds output to within 1e-4; asserted in the code):

| Case | Order | Predicted risk | Raw output (log-odds) | Top three contributions |
|---|---|---|---|---|
| highest predicted risk | 106784 | 95.9% | 3.1561 | distance_km +1.057; payment_mode_cod +0.689; rider_load +0.499 |
| near the median | 111172 | 25.3% | -1.0827 | avg_prep_min -1.158; payment_mode_cod +0.794; rider_load -0.567 |
| lowest predicted risk | 100533 | 0.4% | -5.5092 | order_value_inr -1.843; rider_load -0.956; distance_km -0.865 |

**One sentence per prediction, as an operations manager would read it (rewrite in your own words):**

- Order 106784 (highest predicted risk): the model scores it 96% on its risk scale (higher means more likely to cancel; the weighted model overstates absolute risk); the main reasons are that distance_km raises the risk, payment_mode_cod raises the risk, rider_load raises the risk.
- Order 111172 (near the median): the model scores it 25% on its risk scale (higher means more likely to cancel; the weighted model overstates absolute risk); the main reasons are that avg_prep_min lowers the risk, payment_mode_cod raises the risk, rider_load lowers the risk.
- Order 100533 (lowest predicted risk): the model scores it 0% on its risk scale (higher means more likely to cancel; the weighted model overstates absolute risk); the main reasons are that order_value_inr lowers the risk, rider_load lowers the risk, distance_km lowers the risk.

## Task 16: saved artefact

- **File:** `models/cancel_pipeline.joblib` (saved with `joblib.dump(..., compress=3)`), 0.004 MB (limit 25 MB).
- **SHA-256:** `9a992cb49b03c7710759d7feeb81c8b4fa8e2db744fc4a31da937aaa54902cfd`
- **Model inside:** (a) Logistic regression, default, fitted on the whole training set; `build_features` is the first pipeline step. Use it with the threshold in `models/cancel_threshold.json`.
- **Security note:** a `.joblib` file is a pickle and can run code when loaded, so a model file must never be loaded from an untrusted source.
