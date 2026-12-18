"""Drift detection on the six raw serving inputs.  Run from the repo root:
    python mlops/drift.py
Compares data/test.csv (as the "current" data) against data/train.csv (the reference) with two
methods: the two-sample Kolmogorov-Smirnov test and the Population Stability Index (PSI). Then
repeats the comparison against a deliberately shifted copy of the test set, to show the methods
actually detect a real shift.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "rider_load", "prep_time_min",
                 "promo_used"]
# prep_time_min and rider_load: rider_load is used by the model; prep_time_min was excluded by
# the Part B leakage register, but both are still monitored here as raw data inputs. A column
# the model does not use is marked "not a reference model" rather than skipped outright, because
# drift in it can still signal a change in how orders are being generated upstream.
NOT_MODEL_FEATURE = {"prep_time_min": "not a reference model feature (excluded by the Part B "
                                     "leakage register); monitored as a data input only"}
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
N_BINS = 10
EPS = 1e-4


def psi_numeric(reference, current, n_bins=N_BINS):
    """PSI with bin edges from the reference quantiles; duplicate edges (few distinct values)
    are dropped, so the number of bins actually used can be less than n_bins."""
    ref = pd.Series(reference).dropna().to_numpy()
    cur = pd.Series(current).dropna().to_numpy()
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))       # drop duplicate edges
    edges[0], edges[-1] = -np.inf, np.inf                 # catch any out-of-range current values
    bins_used = len(edges) - 1

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_share = ref_counts / ref_counts.sum()
    cur_share = cur_counts / cur_counts.sum()
    ref_share = np.where(ref_share == 0, EPS, ref_share)   # 1e-4 added to empty bins
    cur_share = np.where(cur_share == 0, EPS, cur_share)
    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi, bins_used


def psi_categorical(reference, current, categories):
    ref = pd.Series(reference).fillna("missing").astype(str)
    cur = pd.Series(current).fillna("missing").astype(str)
    ref_share = ref.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    cur_share = cur.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    ref_share = np.where(ref_share == 0, EPS, ref_share)
    cur_share = np.where(cur_share == 0, EPS, cur_share)
    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi


def flag(psi):
    if psi < 0.1:
        return "no drift"
    if psi < 0.2:
        return "monitor"
    return "significant drift"


def drift_report(reference_df, current_df, label):
    rows = []
    for col in NUMERIC_INPUTS:
        ks_stat, ks_p = ks_2samp(reference_df[col].dropna(), current_df[col].dropna())
        psi, bins_used = psi_numeric(reference_df[col], current_df[col])
        note = NOT_MODEL_FEATURE.get(col, "")
        rows.append((col, bins_used, float(ks_stat), float(ks_p), psi, flag(psi), note))
    weather_psi = psi_categorical(reference_df["weather"], current_df["weather"], WEATHER_CATEGORIES)
    rows.append(("weather (4 categories)", len(WEATHER_CATEGORIES), None, None, weather_psi,
                flag(weather_psi), "categorical: PSI only, no KS test"))

    print(f"\n{label}")
    print(f"{'feature':<24} {'bins':>5} {'KS stat':>9} {'KS p':>9} {'PSI':>8}  {'flag'}")
    for col, bins_used, ks_stat, ks_p, psi, fl, note in rows:
        ks_str = f"{ks_stat:.4f}" if ks_stat is not None else "n/a"
        p_str = f"{ks_p:.4g}" if ks_p is not None else "n/a"
        print(f"{col:<24} {bins_used:>5} {ks_str:>9} {p_str:>9} {psi:>8.4f}  {fl}" +
              (f"   [{note}]" if note else ""))
    return rows


def make_shifted_test(test, seed=42):
    """distance_km + 4 for every row; weather relabelled (including missing rows) to heavy_rain
    at random until heavy_rain is exactly 25% of rows, rounded to the nearest whole row."""
    rng = np.random.default_rng(seed)
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4

    n = len(shifted)
    target_heavy = round(0.25 * n)
    current_heavy = int((shifted["weather"] == "heavy_rain").sum())
    need = target_heavy - current_heavy
    non_heavy_idx = shifted.index[shifted["weather"] != "heavy_rain"].to_numpy()
    chosen = rng.choice(non_heavy_idx, size=need, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    print(f"Shifted set: distance_km +4 for all {n} rows; relabelled {need} rows to heavy_rain "
          f"(from {current_heavy} to {target_heavy}, exactly {target_heavy / n:.1%} of rows).")
    return shifted


if __name__ == "__main__":
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    unshifted_rows = drift_report(train, test, "(a) Reference (data/train.csv) vs unshifted data/test.csv")
    shifted = make_shifted_test(test)
    shifted_rows = drift_report(train, shifted, "(b) Reference (data/train.csv) vs SHIFTED test set")

    dist_unshifted = next(r for r in unshifted_rows if r[0] == "distance_km")[4]
    dist_shifted = next(r for r in shifted_rows if r[0] == "distance_km")[4]
    print(f"\ndistance_km PSI: unshifted = {dist_unshifted:.4f} ({flag(dist_unshifted)}), "
          f"shifted = {dist_shifted:.4f} ({flag(dist_shifted)})")
    print("\nRetraining rule: if any monitored feature's PSI rises above 0.2 (significant drift) "
          "on two consecutive scheduled checks, trigger a retraining run on the most recent "
          "labelled data; if only one check shows it, log a warning and recheck at the next "
          "scheduled interval before acting, since a single PSI spike can be noise rather than a "
          "lasting shift.")