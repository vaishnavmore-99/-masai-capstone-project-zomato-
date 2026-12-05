# Part A data audit

Missing cells = total missing values across distance_km, prep_time_min, rider_load and weather.

| Step | Description | Rows | Missing cells | Note |
|---|---|---|---|---|
| 0 | raw file loaded | 12,400 | 1,245 |  |
| 1 | remove exact duplicate rows | 12,000 | 1,200 |  |
| 2 | standardise strings (strip, title-case city, Bangalore->Bengaluru, 'NA'->missing in weather) | 12,000 | 1,440 |  |
| 3 | correct types (order_value_inr float, order_ts datetime with two explicit formats) | 12,000 | 1,440 |  |
| 4 | remove impossible values (items == 0, distance_km < 0) | 11,960 | 1,437 |  |
| 5a | flag value outliers - train set | 9,568 | 1,148 | 124 flagged; fences [-589.0, 2059.0] from train |
| 5b | flag value outliers - test set | 2,392 | 289 | 30 flagged; same fences |
| 6a | impute - train set | 9,568 | 0 | fills from train: distance_km=3.56, prep_time_min=18.2, rider_load=2.0, weather=clear |
| 6b | impute - test set | 2,392 | 0 | same train fills |
