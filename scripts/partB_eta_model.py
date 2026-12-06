"""Part B, Stage 1: delivery-time (ETA) regression.  Run from the repo root:
    python scripts/partB_eta_model.py
Built step by step.  Step 1 = task 1, step 2 = task 2, step 3 = task 3.
RULE for all of Part B: the test set is only used to REPORT final figures,
never to choose a model, a setting, a feature or a threshold.
"""
import hashlib
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features,  # noqa: E402
                          make_pipeline, make_preprocessor)

TARGET = "delivery_time_min"
SUCCESS_REDUCTION = 0.30          # the final model must cut test RMSE by >= 30 %

train = pd.read_csv("data/train.csv")   # Part A split (missing values still present)
test = pd.read_csv("data/test.csv")
report = []                             # lines of reports/partB_eta_model.md


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


# ------------------------------------------------------------- TASK 1
baseline_value = train[TARGET].mean()                       # learned from TRAIN only
baseline_rmse = rmse(test[TARGET], np.full(len(test), baseline_value))
target_rmse = (1 - SUCCESS_REDUCTION) * baseline_rmse

print(f"Baseline prediction (training mean): {baseline_value:.2f} min")
print(f"Baseline test RMSE: {baseline_rmse:.3f} min")
print(f"Success criterion: final test RMSE <= {target_rmse:.3f} min")

report += [
    "# Part B, Stage 1: delivery-time (ETA) regression\n",
    "## Task 1: problem framing\n",
    "- **Business brief:** show customers a delivery time they can trust.",
    f"- **Target:** `{TARGET}` (minutes).",
    "- **Problem type:** supervised regression on one row per order.",
    "- **Success metric:** RMSE in minutes (it punishes large misses, which hurt trust most).",
    f"- **Baseline:** predict the training-set mean ({baseline_value:.2f} min) for every order.",
    f"- **Baseline test RMSE:** {baseline_rmse:.3f} min (reporting figure only, not used for any choice).",
    f"- **Success criterion:** the final model must reduce test RMSE by at least "
    f"{SUCCESS_REDUCTION:.0%}, i.e. reach a test RMSE of {target_rmse:.3f} min or lower.\n",
]

# ------------------------------------------------------------- TASK 2
# Frequency counts: computed ONCE from the training set. They use no target, so using
# the whole training set (not per CV fold) cannot leak the answer.
freq_counts = train["restaurant_id"].value_counts().to_dict()
X_train = train.drop(columns=[TARGET])


def design_matrix(linear):
    """Run build_features + preprocessing on the training set and return a dense array."""
    steps = Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
    ])
    X = steps.fit_transform(X_train)
    return X.toarray() if hasattr(X, "toarray") else X


X_lin = design_matrix(linear=True)                 # drop="first"  (linear family)
rank_lin = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
print(f"Linear design (drop='first'):  rank = {rank_lin}   X.shape[1] + 1 = {X_lin.shape[1] + 1}")
assert rank_lin == X_lin.shape[1] + 1, "linear design matrix is not full column rank"

X_full = design_matrix(linear=False)               # full one-hot (trees)
rank_full = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_full)), X_full])))
print(f"Full one-hot (no drop):        rank = {rank_full}   X.shape[1] + 1 = {X_full.shape[1] + 1}  "
      f"(rank-deficient by {X_full.shape[1] + 1 - rank_full})")

leakage = [
    ("order_id", "Excluded", "Row identifier. Carries no information about delivery time and invites memorisation."),
    ("customer_id", "Excluded", "Identifier with ~1,800 values; no customer attributes are joined for the ETA model."),
    ("restaurant_id", "Excluded as raw id", "Replaced by `restaurant_freq` (frequency encoding) plus the joined restaurant attributes."),
    ("order_ts", "Excluded as raw timestamp", "Replaced by `is_peak`, `hour_sin`, `hour_cos`."),
    ("prep_time_min", "Excluded", "NOT known when the estimate is shown: it is the realised kitchen time, only known after the restaurant has prepared the food. The restaurant's average prep time (`avg_prep_min`) is known in advance and is used instead."),
    ("rider_load", "Kept", "Known when the estimate is shown: it is the platform's own count of orders the assigned rider is already carrying at dispatch."),
    ("delivery_time_min", "Excluded (target)", "This is the quantity being predicted."),
    ("cancelled", "Excluded", "Outcome only known after the order ends; also the Stage 2 target."),
    ("refund_issued", "Excluded", "Leaks the outcome: every cancelled order has a refund. Only exists after the order fails."),
]
kept = ["items", "order_value_inr", "distance_km", "weather", "city", "payment_mode", "promo_used"]
print("Kept orders.csv columns used directly:", ", ".join(kept))

report += [
    "## Task 2: features, rank check and leakage register\n",
    "**Pipeline:** `build_features` is the first step (a `FunctionTransformer` with "
    "`kw_args={\"freq_counts\": ...}`), followed by imputation, scaling and one-hot encoding "
    "fitted on training data only. The restaurant frequency counts are computed once from the "
    "training set; they use no target, so this is acceptable.\n",
    f"**Numeric features ({len(NUMERIC_FEATURES)}):** " + ", ".join(NUMERIC_FEATURES) + ".\n",
    "**Categorical features:** " + ", ".join(CATEGORICAL_FEATURES) + ".\n",
    "**Rank check (training set, with an intercept column):**\n",
    "| Design | Columns + intercept | Matrix rank |",
    "|---|---|---|",
    f"| Linear family (`drop=\"first\"`) | {X_lin.shape[1] + 1} | {rank_lin} (full rank) |",
    f"| Full one-hot, no drop | {X_full.shape[1] + 1} | {rank_full} (rank-deficient) |\n",
    "**Leakage register (every column of `orders.csv` that is not used as-is):**\n",
    "| Column | Decision | Reason |",
    "|---|---|---|",
] + [f"| {c} | {d} | {r} |" for c, d, r in leakage] + [
    "",
    f"Columns used directly: {', '.join('`' + k + '`' for k in kept)}.\n",
]

# ------------------------------------------------------------- TASK 3
y_train = train[TARGET]
cv5 = KFold(n_splits=5, shuffle=True, random_state=42)     # same folds for every model


def cv_rmse(model, linear):
    """Mean 5-fold cross-validated RMSE on the TRAINING set (pipeline is refitted per fold)."""
    pipe = make_pipeline(model, freq_counts, linear=linear)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv5, scoring="neg_root_mean_squared_error")
    return float(-scores.mean())


lin_cv = cv_rmse(LinearRegression(), linear=True)
print(f"Linear regression  5-fold CV RMSE: {lin_cv:.3f}")

knn_rows = []
for k in range(3, 32, 2):                                   # odd k from 3 to 31
    knn_rows.append((k, cv_rmse(KNeighborsRegressor(n_neighbors=k), linear=False)))
best_k, best_knn = min(knn_rows, key=lambda r: r[1])
print("k   CV RMSE")
for k, r in knn_rows:
    print(f"{k:<3} {r:.3f}" + ("   <- best" if k == best_k else ""))

# Fit the linear model on the full training set and read its coefficients.
lin_pipe = make_pipeline(LinearRegression(), freq_counts, linear=True).fit(X_train, y_train)
prep = lin_pipe.named_steps["prep"]
coefs = lin_pipe.named_steps["model"].coef_
names = list(prep.get_feature_names_out())
num_sd = dict(zip(NUMERIC_FEATURES, prep.named_transformers_["num"].named_steps["scale"].scale_))
onehot = prep.named_transformers_["cat"].named_steps["onehot"]
baseline_of = {col: cats[i] for col, cats, i in
               zip(CATEGORICAL_FEATURES, onehot.categories_, onehot.drop_idx_)}


def explain(name, coef):
    kind, _, rest = name.partition("__")
    if kind == "num":
        return (f"{coef:+.2f} min per +1 standard deviation of `{rest}` "
                f"({coef / num_sd[rest]:+.3f} min per raw unit)")
    col = next(c for c in CATEGORICAL_FEATURES if rest.startswith(c + "_"))
    level = rest[len(col) + 1:]
    return (f"{coef:+.2f} min for `{col}` = {level}, compared with the baseline "
            f"category `{baseline_of[col]}`")


order = np.argsort(-np.abs(coefs))[:3]
print("Three largest linear coefficients (by absolute value):")
for i in order:
    print(f"  {names[i]}: {explain(names[i], coefs[i])}")

report += [
    "## Task 3: linear and k-nearest-neighbours regressors\n",
    "Both models run inside the same pipeline (`build_features`, imputation, scaling, one-hot). "
    "Cross-validation uses the training set only: 5 folds, shuffled, seed 42.\n",
    f"**Linear regression:** mean CV RMSE = {lin_cv:.3f} min.\n",
    "**k-nearest neighbours, mean CV RMSE per k:**\n",
    "| k | Mean CV RMSE (min) |",
    "|---|---|",
] + [f"| {k} | {r:.3f}{' (best)' if k == best_k else ''} |" for k, r in knn_rows] + [
    "",
    f"Chosen k = {best_k} (lowest CV RMSE, {best_knn:.3f} min).\n",
    "**Three largest linear coefficients (by absolute value):**\n",
    "| Feature | Meaning in minutes |",
    "|---|---|",
] + [f"| {names[i]} | {explain(names[i], coefs[i])} |" for i in order] + [
    "",
    "A one-hot dummy coefficient is a difference from the baseline category, not an absolute effect.\n",
]



# ------------------------------------------------------------- TASK 4
# Penalty strength (alpha) is chosen by 5-fold CV on the TRAINING set over a log grid.
alphas = np.logspace(-4, 2, 13)                    # 0.0001 ... 100, 13 values (>= 8 needed)
ENET_L1_RATIO = 0.5                                # ElasticNet = half Lasso, half Ridge penalty


def make_model(kind, alpha):
    if kind == "Ridge":
        return Ridge(alpha=alpha)
    if kind == "Lasso":
        return Lasso(alpha=alpha, max_iter=20000)
    return ElasticNet(alpha=alpha, l1_ratio=ENET_L1_RATIO, max_iter=20000)


reg_grid, reg_best, reg_fit = {}, {}, {}
for kind in ["Ridge", "Lasso", "ElasticNet"]:
    reg_grid[kind] = [(a, cv_rmse(make_model(kind, a), linear=True)) for a in alphas]
    reg_best[kind] = min(reg_grid[kind], key=lambda r: r[1])        # (alpha, cv_rmse)
    reg_fit[kind] = make_pipeline(make_model(kind, reg_best[kind][0]), freq_counts,
                                  linear=True).fit(X_train, y_train)

print("Regularisation grid (mean 5-fold CV RMSE):")
print("alpha        " + "  ".join(f"{k:>10}" for k in reg_grid))
for i, a in enumerate(alphas):
    print(f"{a:<12.4g} " + "  ".join(f"{reg_grid[k][i][1]:>10.3f}" for k in reg_grid))

n_features = len(names)
reg_rows = []
for kind in reg_grid:
    c = reg_fit[kind].named_steps["model"].coef_
    n_zero = int(np.sum(c == 0.0))
    reg_rows.append((kind, reg_best[kind][0], reg_best[kind][1], n_zero))
    print(f"{kind:<10} chosen alpha = {reg_best[kind][0]:.4g}  CV RMSE = {reg_best[kind][1]:.3f}  "
          f"coefficients exactly zero: {n_zero} of {n_features}")

lasso_coef = reg_fit["Lasso"].named_steps["model"].coef_
zeroed = [names[i] for i in range(n_features) if lasso_coef[i] == 0.0]
print("Lasso zeroed:", ", ".join(zeroed) if zeroed else "none")

report += [
    "## Task 4: regularisation (Ridge, Lasso, ElasticNet)\n",
    f"The penalty strength alpha was chosen by 5-fold CV on the training set over a logarithmic "
    f"grid of {len(alphas)} values from {alphas[0]:.0e} to {alphas[-1]:.0e}. "
    f"ElasticNet uses l1_ratio = {ENET_L1_RATIO}.\n",
    "**Mean CV RMSE (min) by alpha:**\n",
    "| alpha | Ridge | Lasso | ElasticNet |",
    "|---|---|---|---|",
] + [f"| {a:.4g} | " + " | ".join(f"{reg_grid[k][i][1]:.3f}" for k in reg_grid) + " |"
     for i, a in enumerate(alphas)] + [
    "",
    "**Chosen strength and number of coefficients set exactly to zero "
    f"(out of {n_features}):**\n",
    "| Model | Chosen alpha | CV RMSE (min) | Coefficients exactly zero |",
    "|---|---|---|---|",
] + [f"| {k} | {a:.4g} | {r:.3f} | {z} |" for k, a, r, z in reg_rows] + [
    "",
    "Lasso zeroed: " + (", ".join(f"`{z}`" for z in zeroed) if zeroed else "no coefficients") + ". "
    "A zeroed one-hot dummy means that category is not different from the baseline category.\n",
    "**Why Lasso can reach exactly zero but Ridge cannot:** [write this in your own words: "
    "the L1 penalty (sum of absolute values) has a sharp corner at zero, so the optimum can "
    "sit exactly on zero; the L2 penalty (sum of squares) is smooth, so it only shrinks "
    "coefficients towards zero without reaching it.]\n",
]
# ------------------------------------------------------------- TASK 5
# ETA validation split: defined ONCE here and reused by every later task (80 / 20 of TRAIN).
train_fit, train_val = train_test_split(train, test_size=0.2, random_state=42)
Xf, yf = train_fit.drop(columns=[TARGET]), train_fit[TARGET]
Xv, yv = train_val.drop(columns=[TARGET]), train_val[TARGET]

# build_features + imputation + one-hot (no drop, for trees), fitted on the 80 % part only.
tree_prep = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(linear=False)),
])
Xf_t = tree_prep.fit_transform(Xf)
Xv_t = tree_prep.transform(Xv)
tree_names = [n.split("__", 1)[1] for n in tree_prep.named_steps["prep"].get_feature_names_out()]
print(f"ETA validation split: fit part {len(train_fit):,} rows, validation part {len(train_val):,} rows")

# Random forest with out-of-bag scoring (OOB R2 vs validation R2).
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True,
                           n_jobs=-1, random_state=42).fit(Xf_t, yf)
rf_oob_r2 = float(rf.oob_score_)
rf_val_r2 = float(r2_score(yv, rf.predict(Xv_t)))
print(f"Random forest   OOB R2 = {rf_oob_r2:.4f}   validation R2 = {rf_val_r2:.4f}")

# XGBoost with early stopping on the validation part (never inside cross_validate / GridSearchCV).
xgb = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8,
                   colsample_bytree=0.8, early_stopping_rounds=50, eval_metric="rmse",
                   random_state=42, n_jobs=-1)
xgb.fit(Xf_t, yf, eval_set=[(Xv_t, yv)], verbose=False)
xgb_val_r2 = float(r2_score(yv, xgb.predict(Xv_t)))
xgb_best_iter = int(xgb.best_iteration)
print(f"XGBoost         validation R2 = {xgb_val_r2:.4f}   best iteration = {xgb_best_iter}")

# Two importance methods for the random forest.
imp_impurity = pd.Series(rf.feature_importances_, index=tree_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf, Xv_t, yv, n_repeats=5, random_state=42, scoring="r2", n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False).head(5)
print("Top 5 impurity importance:   ", ", ".join(f"{n} ({v:.3f})" for n, v in imp_impurity.items()))
print("Top 5 permutation importance:", ", ".join(f"{n} ({v:.3f})" for n, v in imp_perm.items()))

report += [
    "## Task 5: tree ensembles\n",
    f"**ETA validation split (used everywhere):** 80 / 20 split of the training set, "
    f"`random_state=42` ({len(train_fit):,} fit rows, {len(train_val):,} validation rows).\n",
    "| Model | Out-of-bag R2 | Validation R2 | Best iteration |",
    "|---|---|---|---|",
    f"| Random forest (200 trees, min_samples_leaf=5) | {rf_oob_r2:.4f} | {rf_val_r2:.4f} | n/a |",
    f"| XGBoost (early stopping on validation part) | n/a | {xgb_val_r2:.4f} | {xgb_best_iter} |\n",
    "**Five most important features of the random forest:**\n",
    "| Rank | Impurity-based | Permutation (validation part) |",
    "|---|---|---|",
] + [f"| {i + 1} | {a} ({va:.3f}) | {b} ({vb:.3f}) |"
     for i, ((a, va), (b, vb)) in enumerate(zip(imp_impurity.items(), imp_perm.items()))] + [
    "",
    "**Why the two methods may disagree:** [write this in your own words: impurity importance "
    "is measured on training data inside the trees and favours continuous or many-valued features "
    "and splits credit among correlated features; permutation importance measures the real drop "
    "in validation score when one column is shuffled.]\n",
]
     # ------------------------------------------------------------- TASK 6
# Protocol: every choice is made with cross-validation on TRAIN (and the validation split of
# task 5 for val_rmse). The test set is used ONCE, for the single chosen model, at the end.
os.makedirs("experiments", exist_ok=True)
with open("data/train.csv", "rb") as fh:
    # Windows may store line endings as CRLF while GitHub stores LF; hashing the LF form gives
    # the same 64 characters on every machine (and in a fresh clone).
    data_version = hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
print("data_version (SHA-256 of data/train.csv):", data_version)

log_rows, run_specs = [], {}


def cv_scores(pipe):
    """RMSE of each of the 5 folds (training set only)."""
    return -cross_val_score(pipe, X_train, y_train, cv=cv5, scoring="neg_root_mean_squared_error")


def val_rmse_of(pipe):
    """Fit on the 80 % part of the training set, score on the 20 % validation part."""
    return rmse(yv, clone(pipe).fit(Xf, yf).predict(Xv))


def add_run(name, pipe, params, cv_mean, cv_std, notes):
    run_id = f"R{len(log_rows) + 1:02d}"
    fitted_params = pipe.set_params(**params) if params else pipe
    log_rows.append({
        "run_id": run_id, "model": name, "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True, default=str),
        "cv_rmse_mean": round(float(cv_mean), 4), "cv_rmse_std": round(float(cv_std), 4),
        "val_rmse": round(val_rmse_of(fitted_params), 4),
        "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes})
    run_specs[run_id] = (clone(fitted_params), params)


# (a) reference runs: models from tasks 3 and 5 with their earlier settings
for name, model, linear in [
    ("LinearRegression", LinearRegression(), True),
    ("KNN k=15", KNeighborsRegressor(n_neighbors=15), False),
    ("RandomForest 200 trees, leaf 5", RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                                             n_jobs=-1, random_state=42), False),
]:
    pipe = make_pipeline(model, freq_counts, linear=linear)
    sc = cv_scores(pipe)
    add_run(name, pipe, {}, sc.mean(), sc.std(), "reference run from tasks 3 and 5")

# (b) EXHAUSTIVE grid search over the linear family (ElasticNet; l1_ratio 1.0 = Lasso)
en_pipe = make_pipeline(ElasticNet(max_iter=20000), freq_counts, linear=True)
en_grid = {"model__alpha": [0.001, 0.003, 0.01, 0.03, 0.1],
           "model__l1_ratio": [0.2, 0.5, 0.8, 1.0]}
gs = GridSearchCV(en_pipe, en_grid, cv=cv5, scoring="neg_root_mean_squared_error", refit=False)
gs.fit(X_train, y_train)
for i, prm in enumerate(gs.cv_results_["params"]):
    add_run("ElasticNet (grid search)", en_pipe, dict(prm),
            -gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i],
            "exhaustive grid, 20 configurations")

# (c) RANDOMISED search (20 sampled configurations) over XGBoost.
# No early_stopping_rounds here: cross-validation folds carry no validation set.
xgb_pipe = make_pipeline(XGBRegressor(random_state=42, n_jobs=-1), freq_counts, linear=False)
xgb_space = {"model__n_estimators": [100, 200, 300, 400],
             "model__max_depth": [2, 3, 4, 5, 6],
             "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
             "model__subsample": [0.7, 0.85, 1.0],
             "model__colsample_bytree": [0.7, 0.85, 1.0],
             "model__min_child_weight": [1, 3, 5]}
rs = RandomizedSearchCV(xgb_pipe, xgb_space, n_iter=20, cv=cv5, random_state=42,
                        scoring="neg_root_mean_squared_error", refit=False)
rs.fit(X_train, y_train)
for i, prm in enumerate(rs.cv_results_["params"]):
    add_run("XGBoost (randomised search)", xgb_pipe, dict(prm),
            -rs.cv_results_["mean_test_score"][i], rs.cv_results_["std_test_score"][i],
            "randomised search, 20 sampled configurations")

# Choose by cross-validated RMSE only (never by test).
best_row = min(log_rows, key=lambda r: r["cv_rmse_mean"])
best_pipe, best_params = run_specs[best_row["run_id"]]
print(f"{len(log_rows)} runs logged. Chosen by CV: {best_row['run_id']} {best_row['model']} "
      f"{best_row['params_json']}  cv_rmse = {best_row['cv_rmse_mean']}  val_rmse = {best_row['val_rmse']}")

# Refit the chosen configuration on the WHOLE training set and evaluate on TEST exactly once.
final_pipe = clone(best_pipe).fit(X_train, y_train)
X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]
test_pred = final_pipe.predict(X_test)
final_rmse = rmse(y_test, test_pred)
final_mae = float(mean_absolute_error(y_test, test_pred))
final_r2 = float(r2_score(y_test, test_pred))
log_rows.append({**best_row, "run_id": "FINAL",
                 "test_rmse": round(final_rmse, 4), "test_mae": round(final_mae, 4),
                 "test_r2": round(final_r2, 4),
                 "notes": f"chosen run {best_row['run_id']} refit on the whole training set; "
                          "test set evaluated once"})

log_df = pd.DataFrame(log_rows)
log_df.to_csv("experiments/experiment_log.csv", index=False)

reduction = 1 - final_rmse / baseline_rmse
meets = final_rmse <= target_rmse
print(f"FINAL test RMSE = {final_rmse:.3f}  MAE = {final_mae:.3f}  R2 = {final_r2:.4f}")
print(f"Baseline test RMSE = {baseline_rmse:.3f}; reduction = {reduction:.1%}; "
      f"target {target_rmse:.3f} -> {'MET' if meets else 'NOT MET'}")

top = sorted(log_rows[:-1], key=lambda r: r["cv_rmse_mean"])[:8]
report += [
    "## Task 6: validation protocol, tuning and experiment tracking\n",
    "**Protocol:** all choices use 5-fold cross-validation on the training set (seed 42) and the "
    "80 / 20 ETA validation split of task 5. The test set is never used to choose anything; it is "
    "evaluated once, for the single chosen model, in the `FINAL` row of "
    "`experiments/experiment_log.csv`.\n",
    f"**Data version (SHA-256 of `data/train.csv`):** `{data_version}`\n",
    f"**Runs logged:** {len(log_rows) - 1} runs plus the `FINAL` row. Tuning: exhaustive grid search "
    "over ElasticNet (20 configurations) and randomised search over XGBoost (20 sampled "
    "configurations, no early stopping inside cross-validation), plus three reference models.\n",
    "**Best eight runs by mean CV RMSE:**\n",
    "| Run | Model | Parameters | CV RMSE mean | CV RMSE std | Validation RMSE |",
    "|---|---|---|---|---|---|",
] + [f"| {r['run_id']} | {r['model']} | `{r['params_json']}` | {r['cv_rmse_mean']} | "
     f"{r['cv_rmse_std']} | {r['val_rmse']} |" for r in top] + [
    "",
    f"**Chosen by CV:** {best_row['run_id']} ({best_row['model']}).\n",
    "**FINAL row (test set, evaluated once):**\n",
    "| Test RMSE | Test MAE | Test R2 |",
    "|---|---|---|",
    f"| {final_rmse:.3f} | {final_mae:.3f} | {final_r2:.4f} |\n",
    f"**Success criterion:** baseline test RMSE {baseline_rmse:.3f} min, target "
    f"{target_rmse:.3f} min. The final model's test RMSE is {final_rmse:.3f} min, a reduction of "
    f"{reduction:.1%}. The criterion is **{'met' if meets else 'not met'}**.\n",
]
     # ------------------------------------------------------------- TASK 7
# Residual analysis of the FINAL model on the test set. It re-uses `test_pred` from the single
# FINAL evaluation above: nothing is re-fitted and nothing is chosen from these tables.
resid = y_test.to_numpy() - np.asarray(test_pred)           # actual minus predicted
eval_df = pd.DataFrame({"city": test["city"].to_numpy(),
                        "distance_km": test["distance_km"].to_numpy(),
                        "residual": resid})
BAND_CUTS = [0, 3, 6, np.inf]                                # fixed in advance, not tuned
BAND_LABELS = ["short (<= 3 km)", "medium (3 to 6 km)", "long (> 6 km)"]
eval_df["band"] = pd.cut(eval_df["distance_km"], bins=BAND_CUTS, labels=BAND_LABELS)


def seg_rows(frame, by):
    rows = []
    for key, g in frame.groupby(by, observed=True):
        r = g["residual"].to_numpy()
        rows.append((str(key), len(r), float(np.sqrt(np.mean(r ** 2))),
                     float(r.mean()), float(r.std(ddof=1))))
    return rows


res_mean, res_std = float(resid.mean()), float(resid.std(ddof=1))
within5 = float(np.mean(np.abs(resid) <= 5))
within10 = float(np.mean(np.abs(resid) <= 10))
city_rows = seg_rows(eval_df, "city")
band_rows = seg_rows(eval_df.dropna(subset=["band"]), "band")
miss = eval_df[eval_df["distance_km"].isna()]["residual"].to_numpy()
miss_row = ("distance missing", len(miss), float(np.sqrt(np.mean(miss ** 2))),
            float(miss.mean()), float(miss.std(ddof=1)))

print(f"Residuals (actual - predicted): mean = {res_mean:.3f}, std = {res_std:.3f}")
print(f"Within 5 min: {within5:.1%}   within 10 min: {within10:.1%}")
print("RMSE by city:         ", ", ".join(f"{k} {r:.2f}" for k, n, r, m, sd in city_rows))
print("RMSE by distance band:", ", ".join(f"{k} {r:.2f} (n={n})" for k, n, r, m, sd in band_rows))
print(f"Distance missing: n = {miss_row[1]}, RMSE = {miss_row[2]:.2f}, residual std = {miss_row[4]:.2f}")

band_std = [sd for _, _, _, _, sd in band_rows]
widening = all(band_std[i] < band_std[i + 1] for i in range(len(band_std) - 1))
worst = max(band_rows + [miss_row], key=lambda r: r[2])
print("Spread of errors by band:", ", ".join(f"{sd:.2f}" for sd in band_std),
      "-> widening with distance" if widening else "-> no clear widening")


def seg_table(rows):
    return (["| Segment | Orders | RMSE (min) | Residual mean | Residual std |", "|---|---|---|---|---|"]
            + [f"| {k} | {n} | {r:.2f} | {m:+.2f} | {sd:.2f} |" for k, n, r, m, sd in rows])


report += [
    "## Task 7: residual and segment analysis (test set, final model)\n",
    f"**Residuals (actual minus predicted), {len(resid):,} test orders:** mean = {res_mean:+.3f} min, "
    f"standard deviation = {res_std:.3f} min. {within5:.1%} of estimates are within 5 minutes of the "
    f"actual delivery time and {within10:.1%} are within 10 minutes.\n",
    "**RMSE by city:**\n",
] + seg_table(city_rows) + [
    "",
    "**RMSE by distance band** (cut points fixed in advance: short up to 3 km, medium over 3 up to "
    "6 km, long over 6 km; orders with a missing `distance_km` are excluded from this table):\n",
] + seg_table(band_rows) + ["", "**Orders with a missing distance (separate row):**\n"] \
  + seg_table([miss_row]) + [
    "",
    f"**Does the spread grow with distance?** The residual standard deviation across the three "
    f"bands is {', '.join(f'{sd:.2f}' for sd in band_std)} min, so the spread "
    f"{'widens' if widening else 'does not widen steadily'} as distance increases. "
    "[Explain in your own words what this means for how the estimate should be presented, "
    "for example showing a range such as 40 to 50 minutes instead of a single number for long trips.]\n",
    f"**In business language:** [write in your own words] a typical estimate is off by about "
    f"{final_mae:.1f} minutes, and about {within5:.0%} of orders arrive within 5 minutes of the estimate.\n",
    f"**Limitations (two sentences, in your own words):** [for example: the model is least reliable "
    f"for the `{worst[0]}` segment (RMSE {worst[2]:.2f} min); it has no live information such as "
    "traffic or kitchen delays.]\n",
]
  # ------------------------------------------------------------- TASK 8
# Save the FINAL pipeline (build_features -> preprocessing -> model) and prove it works.
os.makedirs("models", exist_ok=True)
MODEL_PATH = "models/eta_pipeline.joblib"
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
assert size_mb < 25, f"model file is {size_mb:.1f} MB, limit is 25 MB"
with open(MODEL_PATH, "rb") as fh:
    model_hash = hashlib.sha256(fh.read()).hexdigest()
print(f"Saved {MODEL_PATH}: {size_mb:.3f} MB   SHA-256 = {model_hash}")

# Reload it and predict five rows of data/test.csv.
loaded = joblib.load(MODEL_PATH)
five = test.head(5).drop(columns=[TARGET])
pred5 = loaded.predict(five)
assert np.allclose(pred5, final_pipe.predict(five)), "reloaded model gives different predictions"
first_name, first_step = loaded.steps[0]
assert first_name == "features" and isinstance(first_step, FunctionTransformer) \
    and "freq_counts" in first_step.kw_args, "build_features must be the first pipeline step"
print("First step of the saved pipeline:", first_name, "(FunctionTransformer with freq_counts inside)")
print("Five test rows  predicted:", np.round(pred5, 1).tolist())
print("Five test rows  actual:   ", test[TARGET].head(5).round(1).tolist())

report += [
    "## Task 8: saved artefact\n",
    f"- **File:** `{MODEL_PATH}` (saved with `joblib.dump(..., compress=3)`).",
    f"- **Size:** {size_mb:.3f} MB (limit 25 MB).",
    f"- **SHA-256:** `{model_hash}`",
    f"- **Model inside:** {best_row['model']} with parameters `{best_row['params_json']}`.",
    "- **Pipeline:** `build_features` is the first step (a `FunctionTransformer` carrying the "
    "restaurant frequency counts), followed by imputation, scaling, one-hot encoding and the model.",
    "- **Check:** the file was reloaded and predicted five rows of `data/test.csv`; the predictions "
    "matched the in-memory model.",
    "- **Security note:** a `.joblib` file is a pickle. Loading it can run arbitrary code, so a "
    "model file must never be loaded from an untrusted source.",
    "- **Loading note:** the pipeline refers to `src.features.build_features`, so load it from the "
    "repository root where the `src` package can be imported.\n",
]
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("written: reports/partB_eta_model.md")