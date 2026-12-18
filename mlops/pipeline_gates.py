"""Release gates for the ETA and cancellation-risk models.  Run from the repo root:
    python mlops/pipeline_gates.py              (normal run, uses data/train.csv and data/test.csv)
    python mlops/pipeline_gates.py --break-constant-feature   (deliberately failing demo run)

Three gates, each returns (passed: bool, reasons: list[str]). The script prints every reason and
calls sys.exit(0) if all three gates pass, sys.exit(1) if any gate fails.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.features  # noqa: E402,F401

ETA_MODEL_PATH = "models/eta_pipeline.joblib"
CANCEL_MODEL_PATH = "models/cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = "models/cancel_threshold.json"
MIN_MINORITY_SHARE = 0.05
MIN_RMSE_REDUCTION = 0.30
RAW_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
           "weather", "payment_mode", "promo_used", "rider_load"]


def gate_data_quality(eta_pipeline, X_raw, y_cancel, min_minority_share=MIN_MINORITY_SHARE):
    reasons, passed = [], True
    prep_only = eta_pipeline[:-1]
    X_transformed = prep_only.transform(X_raw)
    X_transformed = X_transformed.toarray() if hasattr(X_transformed, "toarray") else X_transformed
    feature_names = prep_only.named_steps["prep"].get_feature_names_out()

    if np.isnan(X_transformed).any():
        passed = False
        reasons.append("FAIL: missing values remain after the pipeline's imputation")
    else:
        reasons.append("PASS: no missing values after imputation")

    expected = len(feature_names)
    actual = X_transformed.shape[1]
    if actual != expected:
        passed = False
        reasons.append(f"FAIL: feature count {actual} does not match the expected {expected}")
    else:
        reasons.append(f"PASS: feature count {actual} matches the expected {expected}")

    stds = X_transformed.std(axis=0)
    constant = [feature_names[i] for i in np.where(stds == 0)[0]]
    if constant:
        passed = False
        reasons.append(f"FAIL: constant feature(s) found: {constant}")
    else:
        reasons.append("PASS: no constant feature")

    minority_share = min(y_cancel.mean(), 1 - y_cancel.mean())
    if minority_share < min_minority_share:
        passed = False
        reasons.append(f"FAIL: minority-class share {minority_share:.3%} is below the "
                       f"{min_minority_share:.0%} threshold")
    else:
        reasons.append(f"PASS: minority-class share {minority_share:.3%} is at least "
                       f"{min_minority_share:.0%}")
    return passed, reasons


def gate_model(eta_pipeline, cancel_pipeline, X_raw, y_eta, y_cancel, baseline_rmse,
              min_reduction=MIN_RMSE_REDUCTION):
    reasons, passed = [], True
    eta_pred = eta_pipeline.predict(X_raw)
    rmse = float(np.sqrt(np.mean((y_eta.to_numpy() - eta_pred) ** 2)))
    reduction = 1 - rmse / baseline_rmse
    if reduction < min_reduction:
        passed = False
        reasons.append(f"FAIL: ETA test RMSE reduction {reduction:.1%} is below the required "
                       f"{min_reduction:.0%} (RMSE {rmse:.3f} vs baseline {baseline_rmse:.3f})")
    else:
        reasons.append(f"PASS: ETA test RMSE reduction {reduction:.1%} meets the required "
                       f"{min_reduction:.0%} (RMSE {rmse:.3f} vs baseline {baseline_rmse:.3f})")

    cancel_proba = cancel_pipeline.predict_proba(X_raw)[:, 1]
    if np.isnan(cancel_proba).any():
        passed = False
        reasons.append("FAIL: cancel-risk predicted probabilities contain NaN")
    else:
        reasons.append("PASS: cancel-risk predicted probabilities contain no NaN")

    pr_auc = float(average_precision_score(y_cancel, cancel_proba))
    pos_rate = float(y_cancel.mean())
    if pr_auc < 2 * pos_rate:
        passed = False
        reasons.append(f"FAIL: cancel-risk PR-AUC {pr_auc:.4f} is below twice the positive rate "
                       f"{2 * pos_rate:.4f}")
    else:
        reasons.append(f"PASS: cancel-risk PR-AUC {pr_auc:.4f} is at least twice the positive "
                       f"rate {2 * pos_rate:.4f}")
    return passed, reasons, eta_pred, cancel_proba


def gate_output(eta_pred, cancel_proba, threshold):
    reasons, passed = [], True
    flags = (cancel_proba >= threshold).astype(int)
    bad_labels = set(np.unique(flags)) - {0, 1}
    if bad_labels:
        passed = False
        reasons.append(f"FAIL: cancel-risk labels outside {{0, 1}}: {bad_labels}")
    else:
        reasons.append("PASS: cancel-risk labels are only 0 or 1")

    if not (eta_pred > 0).all():
        passed = False
        n_bad = int((eta_pred <= 0).sum())
        reasons.append(f"FAIL: {n_bad} ETA prediction(s) are not positive")
    else:
        reasons.append("PASS: all ETA predictions are positive")
    return passed, reasons


def run_all_gates(break_constant_feature=False):
    import json
    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    with open(CANCEL_THRESHOLD_PATH, encoding="utf-8") as fh:
        threshold = json.load(fh)["threshold"]

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    baseline_rmse = float(np.sqrt(np.mean(
        (test["delivery_time_min"].to_numpy() - train["delivery_time_min"].mean()) ** 2)))

    X_raw = test[RAW_COLS].copy()
    if break_constant_feature:
        print("--break-constant-feature: setting distance_km to a single constant value in the "
              "copy of the data used for this run, to demonstrate a deliberately failing gate.\n")
        X_raw["distance_km"] = X_raw["distance_km"].iloc[0]

    print("=" * 70)
    print("GATE 1: data quality")
    p1, r1 = gate_data_quality(eta_pipeline, X_raw, test["cancelled"])
    for line in r1:
        print("  " + line)

    print("=" * 70)
    print("GATE 2: model quality")
    p2, r2, eta_pred, cancel_proba = gate_model(eta_pipeline, cancel_pipeline, X_raw,
                                                test["delivery_time_min"], test["cancelled"],
                                                baseline_rmse)
    for line in r2:
        print("  " + line)

    print("=" * 70)
    print("GATE 3: output sanity")
    p3, r3 = gate_output(eta_pred, cancel_proba, threshold)
    for line in r3:
        print("  " + line)

    overall = p1 and p2 and p3
    print("=" * 70)
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    print(f"The 5 percent minority-share threshold in gate 1 is a configurable parameter "
          f"(MIN_MINORITY_SHARE = {MIN_MINORITY_SHARE}) rather than a fixed constant, because "
          "some target events (such as fraud or rare equipment failure) are naturally rarer than "
          "5 percent of all cases, and a fixed floor would make the gate fail on perfectly healthy "
          "data for those targets.")
    return overall


if __name__ == "__main__":
    ok = run_all_gates(break_constant_feature="--break-constant-feature" in sys.argv)
    sys.exit(0 if ok else 1)