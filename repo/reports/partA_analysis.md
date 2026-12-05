# Part A analysis report (training set only)

Cleaned rows: 11,960. Train: 9,568. Test: 2,392. All statistics below use the imputed training set (9,568 rows).

## Task 5: merged-table summaries (pandas)

### (a) By city and weather

| city | weather | mean_delivery_time | order_count | cancellation_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### (b) Percentage of orders with delivery_time_min above 60

| city | pct_orders_above_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## Task 6: NumPy recomputation (agrees with pandas within 1e-6)

### (a) Percentage of orders per city above 60 minutes

| city | pct_orders_above_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### (b) 5 x 3 matrix of mean delivery time (city x weather)

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

## Task 7: exploratory analysis

### Skewness of delivery_time_min and order_value_inr

| variable | before log | after log |
|---|---|---|
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

### Three features most correlated with delivery_time_min

| feature | pearson r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data-quality table

| dimension | defect found | rows affected (raw file) | fixed by |
|---|---|---|---|
| accuracy | 25 orders with 0 items and 15 orders with negative distance_km | 40 | cleaning step 4 |
| completeness | missing distance_km / prep_time_min / rider_load and 246 weather values stored as the text 'NA' | 1432 | step 2 (NA text -> missing); remaining gaps imputed in task 4 |
| consistency | 2484 dates in dd/mm/YYYY, 1481 city spellings/case variants (incl. Bangalore), 1254 order values stored as 'INR x,xxx' text | 4574 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01..2026-06-30 or in the future: none found | 0 | none needed |

## Task 8: hypothesis tests (alpha = 0.05)

### 8.1 Clear vs rain weather

- Shapiro-Wilk, clear (n=500): W=0.9658, p=2.175e-09
- Shapiro-Wilk, rain (n=500): W=0.9823, p=9.232e-06
- Both samples look normal: **False**, so the test used is the **Mann-Whitney U test**.
- H0: mean delivery time is the same in clear and rain weather.
- H1: mean delivery time differs between clear and rain weather.
- Sample means: clear = 51.50 min, rain = 58.28 min.
- Test statistic = 89128.5000, p-value = 3.996e-15, alpha = 0.05.
- Decision: reject H0. Business meaning: rainy weather really does change delivery time, so ETAs shown to customers should account for weather.
- Type I error here: concluding that rain changes delivery time when it really does not.
- Type II error here: failing to notice a real rain effect on delivery time.

### 8.2 Delivery time across the five cities

- H0: mean delivery time is equal in all five cities.
- H1: at least one city has a different mean delivery time.
- Test: Kruskal-Wallis test (chosen from the normality check in 8.1). Statistic = 2.9936, p-value = 0.5589, alpha = 0.05.
- Decision: fail to reject H0. Business meaning: delivery time does not differ meaningfully by city, so one ETA approach can serve all five cities.
- City means (min): Bengaluru 54.11, Delhi 53.73, Hyderabad 53.51, Mumbai 54.0, Pune 54.17.

### 8.3 payment_mode vs cancelled (chi-square test of independence)

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- chi-square = 182.2249, dof = 3, p-value = 2.917e-39, alpha = 0.05.
- Decision: reject H0. Business meaning: cancellation rates differ by payment mode, so payment mode is worth using when judging cancellation risk.
- A significant association does not prove that payment mode causes cancellation; other factors (for example distance or order value) may drive both.

### 8.4 95 percent confidence interval for mean delivery_time_min

- n = 9,568, x-bar = 53.9166, s = 14.5575
- CI = x-bar ± 1.96 · s/√n = [53.6249, 54.2083] minutes.
- Interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean.
