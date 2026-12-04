# Zomato Order Intelligence Platform

Capstone project: delivery-time (ETA) regression, cancellation-risk classification,
segmentation/anomaly/recommendation, support assistant, and served API.
All data is synthetic, produced by `data/generate_data.py` (seed 2026).

## Reproduce
```
pip install -r requirements.txt
python data/generate_data.py
```
Python 3.11 or 3.12.

## Data dictionary: `data/orders.csv`

| Column | Type (raw) | Description | Notes |
|---|---|---|---|
| order_id | ... | ... | ... |
| restaurant_id | ... | Key to restaurants.csv | |
| customer_id | ... | Key to customers.csv | |
| city | text | City of the order | Mixed case, "Bangalore" spelling in raw data |
| order_ts | text | Order timestamp | Two formats: `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M` |
| order_value_inr | text | Order value | Stored like `INR 1,240` in raw data |
| items | int | Number of items | Contains impossible 0 values in raw data |
| distance_km | float | Delivery distance | Has missing and negative values in raw data |
| prep_time_min | float | Restaurant prep time | Has missing values |
| rider_load | float | Rider's current load | Has missing values |
| weather | text | Weather at order time | Has missing values and the text `NA` |
| payment_mode | text | Payment method | |
| cancelled | 0/1 | Whether the order was cancelled | Target for Part B Stage 2 |
| delivery_time_min | float | Delivery time in minutes | Target for Part B Stage 1 |

## Other files

- `data/restaurants.csv`: one line on what it holds
- `data/customers.csv`: ...
- `data/anomaly_truth.csv`: ...
- `data/interactions.csv`: ...
- `data/tickets.csv`: ...
- `data/help_center.json`: ...
- `data/golden_set.json`: ...
