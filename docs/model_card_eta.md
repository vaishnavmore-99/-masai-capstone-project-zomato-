# Model card: delivery-time (ETA) model

## Intended use
Estimate how many minutes a food-delivery order will take to arrive, shown to the customer at
order time and used internally to plan rider assignment. It is intended as a customer-facing
estimate, not a guaranteed delivery contract, and is not intended for orders placed outside the
five served cities or outside the weather and distance ranges seen in training.

## Training data
Part A's cleaned, stratified 80/20 split of `data/orders.csv` (seed 42): 9,568 training orders,
2,392 test orders, from five cities (Bengaluru, Mumbai, Delhi, Hyderabad, Pune) between
2026-01-01 and 2026-06-30. The target is `delivery_time_min`.

## Metrics
- **Overall (test set):** baseline (training-mean predictor) RMSE 14.750 minutes; chosen model
  (ElasticNet, selected by cross-validated RMSE) test RMSE 5.577 minutes, a 62.2% reduction;
  MAE 4.147 minutes; R² 0.8570.
- **By segment (from Part B, task 7):** RMSE by city ranges from about 5.28 (Bengaluru) to 6.25
  minutes (Pune); RMSE by distance band widens from about 4.35 minutes (short trips) to 5.92
  minutes (long trips); orders with a missing `distance_km` have the weakest RMSE, about 14.17
  minutes, close to the baseline.

## Limitations
- The model has no live information (current traffic, kitchen backlog beyond the restaurant's
  historical average, rider location), so it cannot react to a one-off event such as an accident
  on the route.
- It is noticeably less reliable when `distance_km` is missing: it falls back to the median
  distance and loses its single strongest feature, so its error there is close to a naive
  baseline. The API should flag or widen the estimate shown to the customer in that case.
- The error spread widens with distance, so a single point estimate understates the true
  uncertainty on long trips; a range would communicate this more honestly than one number.
- Trained only on synthetic data for five cities in a six-month window; it has not been
  validated against real operational data, a sixth city, or a different season.

## Ethical considerations
- The model's biggest driver is `distance_km`, followed by prep time and rider load; none of
  these are proxies for a protected characteristic of the customer, which reduces (but does not
  eliminate) the risk of indirectly discriminating by location-correlated demographics within a
  city.
- The leakage register excludes `prep_time_min` because it is not known at the time the estimate
  is shown to the customer; serving must keep using the same feature set the model was trained
  on, or its real accuracy will differ from what is reported here.