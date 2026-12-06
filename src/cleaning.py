"""Part A: cleaning, assertions, train/test split, outlier flag and imputation.

Run from the repository root (see scripts/partA_clean_and_audit.py).
Cleaning steps 1-4 are applied in the order required by the brief and each step is
logged (row count + missing-cell count) to reports/partA_data_audit.md.
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/orders.csv"
AUDIT_PATH = "reports/partA_data_audit.md"
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-06-30 23:59")


# ----------------------------------------------------------------- audit log
def missing_count(df):
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _audit_init(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Part A data audit\n\n")
        f.write("Missing cells = total missing values across distance_km, prep_time_min, "
                "rider_load and weather.\n\n")
        f.write("| Step | Description | Rows | Missing cells | Note |\n")
        f.write("|---|---|---|---|---|\n")


def _audit_add(path, step, desc, df, note=""):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"| {step} | {desc} | {len(df):,} | {missing_count(df):,} | {note} |\n")


# ------------------------------------------------------------------ loading
def load_raw(path=RAW_PATH):
    """keep_default_na=False keeps the text 'NA' as text until cleaning step 2;
    genuinely empty cells still load as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


# ------------------------------------------------------------ task 2: clean
def clean_orders(df, audit_path=AUDIT_PATH):
    _audit_init(audit_path)
    df = df.copy()
    _audit_add(audit_path, "0", "raw file loaded", df)

    # cleaning step 1: exact duplicate rows (keep first)
    df = df.drop_duplicates(keep="first")
    _audit_add(audit_path, "1", "remove exact duplicate rows", df)

    # cleaning step 2: standardise strings
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].mask(df["weather"] == "NA", np.nan)
    _audit_add(audit_path, "2", "standardise strings (strip, title-case city, "
               "Bangalore->Bengaluru, 'NA'->missing in weather)", df)

    # cleaning step 3: correct types
    df["order_value_inr"] = (df["order_value_inr"].astype(str)
                             .str.replace(r"[^0-9.\-]", "", regex=True).astype(float))
    ts = df["order_ts"].astype(str)
    is_iso = ts.str.match(r"^\d{4}-\d{2}-\d{2} ")
    parsed = pd.concat([
        pd.to_datetime(ts[is_iso], format="%Y-%m-%d %H:%M"),
        pd.to_datetime(ts[~is_iso], format="%d/%m/%Y %H:%M"),
    ]).reindex(df.index)
    df["order_ts"] = parsed
    _audit_add(audit_path, "3", "correct types (order_value_inr float, order_ts datetime "
               "with two explicit formats)", df)

    # cleaning step 4: impossible values
    df = df[(df["items"] != 0) & ~(df["distance_km"] < 0)]
    _audit_add(audit_path, "4", "remove impossible values (items == 0, distance_km < 0)", df)

    return df.reset_index(drop=True)


# --------------------------------------------------------- task 3: assertions
def assert_clean(df):
    assert not df.duplicated().any(), "duplicate rows remain"
    assert sorted(df["city"].unique()) == sorted(VALID_CITIES), \
        f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance_km found"
    assert df["order_ts"].notna().all(), "unparsed order_ts found"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-06-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    return True


# ------------------------------------------------------------- task 4: split
def split_train_test(df):
    """80/20 split, seed 42, stratified on cancelled. Done BEFORE any statistics."""
    train, test = train_test_split(df, test_size=0.2, random_state=42,
                                   stratify=df["cancelled"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train, test, audit_path=AUDIT_PATH):
    """Add is_value_outlier (1.5*IQR fences learned on TRAIN only). Rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    note = f"fences [{lo:.1f}, {hi:.1f}] from train"
    _audit_add(audit_path, "5a", "flag value outliers - train set", train,
               f"{int(train['is_value_outlier'].sum()):,} flagged; {note}")
    _audit_add(audit_path, "5b", "flag value outliers - test set", test,
               f"{int(test['is_value_outlier'].sum()):,} flagged; same fences")
    return train, test


def impute_train_test(train, test, audit_path=AUDIT_PATH):
    """Medians (numeric) and mode (weather) computed on TRAIN only, applied to both."""
    train, test = train.copy(), test.copy()
    fills = {c: train[c].median() for c in ["distance_km", "prep_time_min", "rider_load"]}
    fills["weather"] = train["weather"].mode().iloc[0]
    for d in (train, test):
        for col, val in fills.items():
            d[col] = d[col].fillna(val)
    assert missing_count(train) == 0 and missing_count(test) == 0, "missing values remain"
    note = "fills from train: " + ", ".join(f"{k}={v}" for k, v in fills.items())
    _audit_add(audit_path, "6a", "impute - train set", train, note)
    _audit_add(audit_path, "6b", "impute - test set", test, "same train fills")
    return train, test, fills
