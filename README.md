# Zomato Order Intelligence Platform

Capstone project. All data is synthetic and produced by `data/generate_data.py` (seed 2026).
Status: Part A (data foundation and statistical audit) is complete; Parts B to E are still to do.

## How to reproduce (Python 3.11 or 3.12)

```
pip install -r requirements.txt
python data/generate_data.py
python scripts/partA_clean_and_audit.py
```

## Repository layout

- `data/` generator, generated files, train/test splits
- `src/cleaning.py` cleaning, assertions, split, outlier flag, imputation
- `src/analysis_partA.py` merge, NumPy exercise, EDA, hypothesis tests
- `scripts/partA_clean_and_audit.py` runs all of Part A
- `reports/partA_data_audit.md` row and missing-value counts after each cleaning step
- `reports/partA_analysis.md` tables for tasks 5 to 8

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
| refund_issued | 1 if a refund was issued | leaks the cancellation outcome, so it is not used as a feature |

## Other files

- `data/restaurants.csv`: one row per restaurant with cuisine, rating, average prep time and price tier.
- `data/customers.csv`: one row per customer with city and behaviour shares used for segmentation.
- `data/anomaly_truth.csv`: order ids of the 120 abnormal baskets injected on purpose.
- `data/interactions.csv`: a separate rating panel (user, restaurant, rating) for the recommender.
- `data/tickets.csv`: 600 support tickets with text and category.
- `data/help_center.json`: 18 help-centre policy documents.
- `data/golden_set.json`: 16 questions with the expected policy document id.
- `data/train.csv`, `data/test.csv`: 80/20 split of the cleaned orders (with `is_value_outlier`, missing values kept).
- `data/train_imputed.csv`, `data/test_imputed.csv`: the same split after imputation using training-set statistics.

## Part A results in brief

Cleaned orders: 11,960. Train 9,568, test 2,392 (seed 42, stratified on `cancelled`).
See `reports/partA_data_audit.md` and `reports/partA_analysis.md`.
