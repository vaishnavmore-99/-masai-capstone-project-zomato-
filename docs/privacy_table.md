# Privacy classification of every generated data file

**Definitions used below.** A **direct identifier** points to one specific person or restaurant
on its own (an id, a name). A **quasi-identifier** does not identify someone alone but can, in
combination with other quasi-identifiers, narrow down to one person (city plus a precise
behaviour pattern, for example). **Pseudonymisation** replaces a direct identifier with a
different, consistent token (so the same person always gets the same token, and records about
them can still be linked together, but the token alone does not reveal who they are) — it is
reversible if the mapping is kept safe. **Anonymisation** removes or so thoroughly alters the
identifying information that the original person cannot be recovered, even with the mapping;
it is not reversible by design.

## restaurants.csv

| Column | Classification |
|---|---|
| restaurant_id | Direct identifier |
| cuisine | Non-identifying |
| rating | Non-identifying |
| avg_prep_min | Non-identifying |
| price_tier | Non-identifying |

## customers.csv

| Column | Classification |
|---|---|
| customer_id | Direct identifier |
| city | Quasi-identifier |
| monthly_orders | Quasi-identifier |
| avg_order_value_inr | Quasi-identifier |
| promo_share | Non-identifying |
| late_night_share | Quasi-identifier |

## orders.csv

| Column | Classification |
|---|---|
| order_id | Direct identifier (of the order, not the person) |
| customer_id | Direct identifier |
| restaurant_id | Direct identifier |
| order_ts | Quasi-identifier |
| city | Quasi-identifier |
| items | Non-identifying |
| order_value_inr | Non-identifying |
| distance_km | Quasi-identifier |
| prep_time_min | Non-identifying |
| rider_load | Non-identifying |
| weather | Non-identifying |
| payment_mode | Non-identifying |
| promo_used | Non-identifying |
| delivery_time_min | Non-identifying |
| cancelled | Non-identifying |
| refund_issued | Non-identifying |

## anomaly_truth.csv

| Column | Classification |
|---|---|
| order_id | Direct identifier (of the order) |

## interactions.csv

| Column | Classification |
|---|---|
| user_id | Direct identifier (a separate id space from customer_id) |
| restaurant_id | Direct identifier |
| rating | Non-identifying |

## tickets.csv

| Column | Classification |
|---|---|
| ticket_id | Direct identifier (of the ticket) |
| text | Quasi-identifier (free text can incidentally contain names, addresses or other personal detail) |
| category | Non-identifying |

## help_center.json

| Key | Classification |
|---|---|
| doc_id | Non-identifying |
| text | Non-identifying |

## golden_set.json

| Key | Classification |
|---|---|
| question | Non-identifying |
| expected_doc_id | Non-identifying |

## Decision: how predictions should store identifiers

**Decision: pseudonymise, never store in the clear, and never fully anonymise.**

- `customer_id`, `restaurant_id` and `order_id` should be **pseudonymised** (replaced with a
  separate, internal-only token) wherever a prediction or log entry needs to be linked back to
  a specific order later — for example to audit a cancel-risk flag, to investigate a complaint,
  or to retrain on corrected labels. Pseudonymisation keeps that link available to authorised
  staff while keeping the identifier out of anything exported, logged in plain text, or shown
  to a third party.
- Full **anonymisation** is not appropriate for prediction storage, because the whole point of
  storing a prediction is to be able to trace it back to the order it was made for (for
  debugging, dispute handling, and fairness audits); an anonymised record cannot be linked back
  to anything, which would make those uses impossible.
- This is exactly why `logs/predictions.jsonl` (task 4) stores only `timestamp`, `endpoint`,
  `model_version` and `prediction` and never the raw request body: it already avoids storing any
  identifier at all for routine monitoring, and only a pseudonymised, access-controlled table
  (not the day-to-day log) should carry the id-to-order mapping for the cases that genuinely
  need it.