# Part B, Stage 1: delivery-time (ETA) regression

## Task 1: problem framing

- **Business brief:** show customers a delivery time they can trust.
- **Target:** `delivery_time_min` (minutes).
- **Problem type:** supervised regression on one row per order.
- **Success metric:** RMSE in minutes (it punishes large misses, which hurt trust most).
- **Baseline:** predict the training-set mean (53.92 min) for every order.
- **Baseline test RMSE:** 14.750 min (reporting figure only, not used for any choice).
- **Success criterion:** the final model must reduce test RMSE by at least 30%, i.e. reach a test RMSE of 10.325 min or lower.

## Task 2: features, rank check and leakage register

**Pipeline:** `build_features` is the first step (a `FunctionTransformer` with `kw_args={"freq_counts": ...}`), followed by imputation, scaling and one-hot encoding fitted on training data only. The restaurant frequency counts are computed once from the training set; they use no target, so this is acceptable.

**Numeric features (13):** items, order_value_inr, distance_km, rider_load, promo_used, rating, avg_prep_min, price_tier, is_peak, hour_sin, hour_cos, restaurant_freq, dist_x_rain.

**Categorical features:** city, weather, payment_mode, cuisine, distance_band.

**Rank check (training set, with an intercept column):**

| Design | Columns + intercept | Matrix rank |
|---|---|---|
| Linear family (`drop="first"`) | 31 | 31 (full rank) |
| Full one-hot, no drop | 36 | 31 (rank-deficient) |

**Leakage register (every column of `orders.csv` that is not used as-is):**

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Row identifier. Carries no information about delivery time and invites memorisation. |
| customer_id | Excluded | Identifier with ~1,800 values; no customer attributes are joined for the ETA model. |
| restaurant_id | Excluded as raw id | Replaced by `restaurant_freq` (frequency encoding) plus the joined restaurant attributes. |
| order_ts | Excluded as raw timestamp | Replaced by `is_peak`, `hour_sin`, `hour_cos`. |
| prep_time_min | Excluded | NOT known when the estimate is shown: it is the realised kitchen time, only known after the restaurant has prepared the food. The restaurant's average prep time (`avg_prep_min`) is known in advance and is used instead. |
| rider_load | Kept | Known when the estimate is shown: it is the platform's own count of orders the assigned rider is already carrying at dispatch. |
| delivery_time_min | Excluded (target) | This is the quantity being predicted. |
| cancelled | Excluded | Outcome only known after the order ends; also the Stage 2 target. |
| refund_issued | Excluded | Leaks the outcome: every cancelled order has a refund. Only exists after the order fails. |

Columns used directly: `items`, `order_value_inr`, `distance_km`, `weather`, `city`, `payment_mode`, `promo_used`.

## Task 3: linear and k-nearest-neighbours regressors

Both models run inside the same pipeline (`build_features`, imputation, scaling, one-hot). Cross-validation uses the training set only: 5 folds, shuffled, seed 42.

**Linear regression:** mean CV RMSE = 5.418 min.

**k-nearest neighbours, mean CV RMSE per k:**

| k | Mean CV RMSE (min) |
|---|---|
| 3 | 7.942 |
| 5 | 7.543 |
| 7 | 7.343 |
| 9 | 7.267 |
| 11 | 7.247 |
| 13 | 7.236 |
| 15 | 7.225 (best) |
| 17 | 7.232 |
| 19 | 7.259 |
| 21 | 7.283 |
| 23 | 7.297 |
| 25 | 7.311 |
| 27 | 7.325 |
| 29 | 7.337 |
| 31 | 7.349 |

Chosen k = 15 (lowest CV RMSE, 7.225 min).

**Three largest linear coefficients (by absolute value):**

| Feature | Meaning in minutes |
|---|---|
| cat__weather_heavy_rain | +14.03 min for `weather` = heavy_rain, compared with the baseline category `clear` |
| num__distance_km | +11.21 min per +1 standard deviation of `distance_km` (+4.134 min per raw unit) |
| cat__weather_rain | +5.96 min for `weather` = rain, compared with the baseline category `clear` |

A one-hot dummy coefficient is a difference from the baseline category, not an absolute effect.

## Task 4: regularisation (Ridge, Lasso, ElasticNet)

The penalty strength alpha was chosen by 5-fold CV on the training set over a logarithmic grid of 13 values from 1e-04 to 1e+02. ElasticNet uses l1_ratio = 0.5.

**Mean CV RMSE (min) by alpha:**

| alpha | Ridge | Lasso | ElasticNet |
|---|---|---|---|
| 0.0001 | 5.418 | 5.418 | 5.418 |
| 0.0003162 | 5.418 | 5.418 | 5.418 |
| 0.001 | 5.418 | 5.418 | 5.418 |
| 0.003162 | 5.418 | 5.416 | 5.419 |
| 0.01 | 5.418 | 5.414 | 5.432 |
| 0.03162 | 5.418 | 5.418 | 5.509 |
| 0.1 | 5.418 | 5.461 | 5.747 |
| 0.3162 | 5.418 | 5.779 | 6.223 |
| 1 | 5.418 | 6.488 | 7.629 |
| 3.162 | 5.418 | 8.674 | 10.705 |
| 10 | 5.419 | 13.503 | 13.648 |
| 31.62 | 5.428 | 14.555 | 14.555 |
| 100 | 5.481 | 14.555 | 14.555 |

**Chosen strength and number of coefficients set exactly to zero (out of 30):**

| Model | Chosen alpha | CV RMSE (min) | Coefficients exactly zero |
|---|---|---|---|
| Ridge | 1 | 5.418 | 0 |
| Lasso | 0.01 | 5.414 | 11 |
| ElasticNet | 0.001 | 5.418 | 0 |

Lasso zeroed: `num__items`, `num__rating`, `num__hour_sin`, `num__restaurant_freq`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`, `cat__distance_band_d4_very_long`. A zeroed one-hot dummy means that category is not different from the baseline category.

**Why Lasso can reach exactly zero but Ridge cannot:** [write this in your own words: the L1 penalty (sum of absolute values) has a sharp corner at zero, so the optimum can sit exactly on zero; the L2 penalty (sum of squares) is smooth, so it only shrinks coefficients towards zero without reaching it.]

## Task 5: tree ensembles

**ETA validation split (used everywhere):** 80 / 20 split of the training set, `random_state=42` (7,654 fit rows, 1,914 validation rows).

| Model | Out-of-bag R2 | Validation R2 | Best iteration |
|---|---|---|---|
| Random forest (200 trees, min_samples_leaf=5) | 0.8370 | 0.8357 | n/a |
| XGBoost (early stopping on validation part) | n/a | 0.8512 | 159 |

**Five most important features of the random forest:**

| Rank | Impurity-based | Permutation (validation part) |
|---|---|---|
| 1 | distance_km (0.670) | distance_km (1.034) |
| 2 | avg_prep_min (0.129) | avg_prep_min (0.204) |
| 3 | dist_x_rain (0.057) | dist_x_rain (0.089) |
| 4 | rider_load (0.030) | rider_load (0.044) |
| 5 | is_peak (0.024) | is_peak (0.043) |

**Why the two methods may disagree:** [write this in your own words: impurity importance is measured on training data inside the trees and favours continuous or many-valued features and splits credit among correlated features; permutation importance measures the real drop in validation score when one column is shuffled.]

## Task 6: validation protocol, tuning and experiment tracking

**Protocol:** all choices use 5-fold cross-validation on the training set (seed 42) and the 80 / 20 ETA validation split of task 5. The test set is never used to choose anything; it is evaluated once, for the single chosen model, in the `FINAL` row of `experiments/experiment_log.csv`.

**Data version (SHA-256 of `data/train.csv`):** `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`

**Runs logged:** 43 runs plus the `FINAL` row. Tuning: exhaustive grid search over ElasticNet (20 configurations) and randomised search over XGBoost (20 sampled configurations, no early stopping inside cross-validation), plus three reference models.

**Best eight runs by mean CV RMSE:**

| Run | Model | Parameters | CV RMSE mean | CV RMSE std | Validation RMSE |
|---|---|---|---|---|---|
| R15 | ElasticNet (grid search) | `{"model__alpha": 0.01, "model__l1_ratio": 1.0}` | 5.4144 | 0.1694 | 5.4097 |
| R11 | ElasticNet (grid search) | `{"model__alpha": 0.003, "model__l1_ratio": 1.0}` | 5.4165 | 0.1694 | 5.4132 |
| R19 | ElasticNet (grid search) | `{"model__alpha": 0.03, "model__l1_ratio": 1.0}` | 5.4173 | 0.1691 | 5.4049 |
| R10 | ElasticNet (grid search) | `{"model__alpha": 0.003, "model__l1_ratio": 0.8}` | 5.4176 | 0.1693 | 5.4116 |
| R07 | ElasticNet (grid search) | `{"model__alpha": 0.001, "model__l1_ratio": 1.0}` | 5.4179 | 0.1693 | 5.4145 |
| R06 | ElasticNet (grid search) | `{"model__alpha": 0.001, "model__l1_ratio": 0.8}` | 5.418 | 0.1692 | 5.4136 |
| R05 | ElasticNet (grid search) | `{"model__alpha": 0.001, "model__l1_ratio": 0.5}` | 5.4183 | 0.1691 | 5.4124 |
| R01 | LinearRegression | `{}` | 5.4185 | 0.1691 | 5.4151 |

**Chosen by CV:** R15 (ElasticNet (grid search)).

**FINAL row (test set, evaluated once):**

| Test RMSE | Test MAE | Test R2 |
|---|---|---|
| 5.577 | 4.147 | 0.8570 |

**Success criterion:** baseline test RMSE 14.750 min, target 10.325 min. The final model's test RMSE is 5.577 min, a reduction of 62.2%. The criterion is **met**.

## Task 7: residual and segment analysis (test set, final model)

**Residuals (actual minus predicted), 2,392 test orders:** mean = +0.006 min, standard deviation = 5.578 min. 68.4% of estimates are within 5 minutes of the actual delivery time and 94.1% are within 10 minutes.

**RMSE by city:**

| Segment | Orders | RMSE (min) | Residual mean | Residual std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.28 | +0.01 | 5.29 |
| Delhi | 450 | 5.48 | +0.16 | 5.48 |
| Hyderabad | 426 | 5.43 | -0.07 | 5.43 |
| Mumbai | 525 | 5.42 | +0.19 | 5.42 |
| Pune | 473 | 6.25 | -0.29 | 6.25 |

**RMSE by distance band** (cut points fixed in advance: short up to 3 km, medium over 3 up to 6 km, long over 6 km; orders with a missing `distance_km` are excluded from this table):

| Segment | Orders | RMSE (min) | Residual mean | Residual std |
|---|---|---|---|---|
| short (<= 3 km) | 950 | 4.35 | +0.04 | 4.35 |
| medium (3 to 6 km) | 866 | 4.95 | -0.20 | 4.94 |
| long (> 6 km) | 485 | 5.92 | +0.03 | 5.93 |

**Orders with a missing distance (separate row):**

| Segment | Orders | RMSE (min) | Residual mean | Residual std |
|---|---|---|---|---|
| distance missing | 91 | 14.17 | +1.52 | 14.16 |

**Does the spread grow with distance?** The residual standard deviation across the three bands is 4.35, 4.94, 5.93 min, so the spread widens as distance increases. [Explain in your own words what this means for how the estimate should be presented, for example showing a range such as 40 to 50 minutes instead of a single number for long trips.]

**In business language:** [write in your own words] a typical estimate is off by about 4.1 minutes, and about 68% of orders arrive within 5 minutes of the estimate.

**Limitations (two sentences, in your own words):** [for example: the model is least reliable for the `distance missing` segment (RMSE 14.17 min); it has no live information such as traffic or kitchen delays.]

## Task 8: saved artefact

- **File:** `models/eta_pipeline.joblib` (saved with `joblib.dump(..., compress=3)`).
- **Size:** 0.003 MB (limit 25 MB).
- **SHA-256:** `2b9775a06b8450671f78bc4dbb27ee8cf7f80f0e19e2adba5df27ebdc55fe058`
- **Model inside:** ElasticNet (grid search) with parameters `{"model__alpha": 0.01, "model__l1_ratio": 1.0}`.
- **Pipeline:** `build_features` is the first step (a `FunctionTransformer` carrying the restaurant frequency counts), followed by imputation, scaling, one-hot encoding and the model.
- **Check:** the file was reloaded and predicted five rows of `data/test.csv`; the predictions matched the in-memory model.
- **Security note:** a `.joblib` file is a pickle. Loading it can run arbitrary code, so a model file must never be loaded from an untrusted source.
- **Loading note:** the pipeline refers to `src.features.build_features`, so load it from the repository root where the `src` package can be imported.
