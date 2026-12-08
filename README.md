# Zomato Order Intelligence Platform

Capstone project: an end-to-end machine-learning system for a food-delivery platform
(delivery-time estimate, cancellation risk, customer intelligence, support assistant, serving and
responsible AI). All data is synthetic and is produced by `data/generate_data.py` (its own seed is
2026); every other script fixes every random seed to 42.

| Part | Content | Status |
|---|---|---|
| A | Data foundation and statistical audit | done |
| B | ETA regression, cancellation classifier, neural challenger | done |
| C | Customer segmentation, anomaly detection, recommender | done |
| D | Support assistant (triage, retrieval, guardrails, evaluation) | to do |
| E | Serving, MLOps and responsible AI | to do |

## Setup (Python 3.11 or 3.12, CPU only, no accounts or keys)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run every script from the repository root, for example `python scripts/partA_clean_and_audit.py`
(or `PYTHONPATH=. python scripts/<name>.py`). The scripts also switch to the repository root
themselves, so `import src` resolves and all paths are relative to the root.

## Commands that reproduce everything, in order

| # | Command | Key line it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `python scripts/partA_clean_and_audit.py` | `cleaned rows: 11960` and `NumPy vs pandas max absolute difference ... (limit 1e-6)` |
| 3 | `python scripts/partB_eta_model.py` | `FINAL test RMSE = 5.577  MAE = 4.147  R2 = 0.8570`; baseline 14.750, reduction 62.2 %, target MET |
| 4 | `python scripts/partB_cancel_risk.py` | `Best by mean CV PR-AUC: (a) Logistic regression, default`; chosen threshold 0.10; test cost 5324.0 INR per 1,000 orders |
| 5 | `python scripts/partB_neural_challenger.py` | `Best validation PR-AUC 0.2693 at epoch 18`; early stop at epoch 26; network test cost 5612.5 INR per 1,000 orders |
| 6 | `python scripts/partC_customer_intelligence.py` | `chosen K = 3`; z-score F1 1.0000; item-based RMSE 1.0055 against global mean 1.1751 |

Parts D and E commands will be added here when those parts are finished.

## Results in brief

- **Part A:** 12,400 raw orders, 400 duplicates and 40 impossible rows removed, 11,960 cleaned orders;
  stratified split 9,568 train and 2,392 test (seed 42). Reports: `reports/partA_data_audit.md`,
  `reports/partA_analysis.md`.
- **Part B, Stage 1 (ETA):** baseline test RMSE 14.750 minutes; the chosen model (a Lasso-type
  ElasticNet, selected by cross-validation) reaches test RMSE 5.577 minutes, a 62.2 percent
  reduction. 43 tuning runs plus the `FINAL` row are in `experiments/experiment_log.csv`.
  Report: `reports/partB_eta_model.md`.
- **Part B, Stage 2 (cancellation):** about 6.5 percent of orders are cancelled. Logistic regression
  was chosen by cross-validated precision-recall AUC; the decision threshold 0.10 was chosen by
  business cost (INR 120 per missed cancellation, INR 15 per unnecessary call) and cuts the test cost
  from 7,167.6 to 5,324.0 INR per 1,000 orders. Report: `reports/partB_cancel_risk.md`.
- **Part B, Stage 3 (neural challenger):** a 4,289-parameter network does not beat the logistic
  regression (cost 5,612.5 against 5,324.0), so the logistic regression is recommended. Report:
  `reports/partB_neural_challenger.md`.
- **Part C:** K = 3 customer segments; the z-score rule finds all 120 abnormal baskets (F1 1.000);
  the item-based recommender beats the global mean (RMSE 1.0055 against 1.1751). Report:
  `reports/partC_customer_intelligence.md`.

## Repository layout

- `data/` the generator, every file it writes, and the Part A split files
- `src/` importable modules (`cleaning.py`, `features.py`, `analysis_partA.py`)
- `scripts/` one runnable script per part or stage
- `reports/` one report per part or stage
- `experiments/` `experiment_log.csv`
- `models/` `eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`

Folders for Parts D and E (`prompts/`, `app/`, `guardrails/`, `mlops/`, `tests/`, `docs/`) will be
added with those parts.

## Data dictionary: `data/orders.csv` (raw file, 12,400 rows)

| Column | Meaning | Raw-file issue |
|---|---|---|
| order_id | Unique order number | 400 rows are exact duplicates |
| customer_id | Key to `customers.csv` | none |
| restaurant_id | Key to `restaurants.csv` | none |
| order_ts | Time the order was placed | two text formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | City of the order | mixed case, extra spaces, "Bangalore" spelling |
| items | Number of items in the basket | 25 rows equal 0 (impossible) |
| order_value_inr | Basket value in rupees | some stored as text such as `INR 1,240` |
| distance_km | Delivery distance | missing values; 15 rows equal -1 |
| prep_time_min | Restaurant preparation time | missing values |
| rider_load | Orders the rider is carrying | missing values |
| weather | clear, rain or heavy_rain | missing values; some stored as the text `NA` |
| payment_mode | upi, card, cod or wallet | none |
| promo_used | 1 if a promo code was used | none |
| delivery_time_min | Minutes until delivery | none (target of the ETA model) |
| cancelled | 1 if the order was cancelled | none (target of the cancellation model; rare) |
| refund_issued | 1 if a refund was issued | leaks the cancellation outcome, so it is never a feature |

## Other files

- `data/restaurants.csv`: one row per restaurant with cuisine, rating, average prep time and price tier.
- `data/customers.csv`: one row per customer with city and behaviour shares used for segmentation.
- `data/anomaly_truth.csv`: order ids of the 120 abnormal baskets injected on purpose.
- `data/interactions.csv`: a separate rating panel (user, restaurant, rating) for the recommender.
- `data/tickets.csv`: 600 support tickets with text and category.
- `data/help_center.json`: 18 help-centre policy documents.
- `data/golden_set.json`: 16 questions with the expected policy document id.
- `data/train.csv`, `data/test.csv`: 80/20 split of the cleaned orders (with `is_value_outlier`, missing values kept).
- `data/train_imputed.csv`, `data/test_imputed.csv`: the same split after imputation with training-set statistics.

## Notes

- The test set is used only to report final figures; no model, setting, feature or threshold was
  chosen from it.
- Model files (`.joblib`, `.pt`) are pickles. Loading one can run code, so a model file must never be
  loaded from an untrusted source. The saved pipelines refer to `src.features.build_features`, so load
  them from the repository root.
- Every model file is under 25 MB. No API keys or tokens are used anywhere.