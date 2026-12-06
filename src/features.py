"""Feature engineering shared by every Part B model (ETA and cancellation).

build_features(df, freq_counts) is the FIRST step of every saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
Everything that learns from data (imputer, scaler, one-hot categories) comes after it,
inside the pipeline, and is fitted on training data only.
"""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "data", "restaurants.csv")

DISTANCE_BINS = [-np.inf, 2, 5, 8, np.inf]
DISTANCE_LABELS = ["d1_short", "d2_medium", "d3_long", "d4_very_long"]

NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "rider_load", "promo_used",
    "rating", "avg_prep_min", "price_tier",          # joined from restaurants.csv
    "is_peak", "hour_sin", "hour_cos",               # from order_ts
    "restaurant_freq",                               # frequency encoding of restaurant_id
    "dist_x_rain",                                   # interaction feature
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine",
                        "distance_band"]             # distance_band = binned feature


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(df, freq_counts):
    """Return df plus the engineered columns. Uses no target and no test statistics."""
    out = df.copy().reset_index(drop=True)

    # (a) join restaurants.csv (left join keeps every order)
    rest = _restaurants()
    out = out.drop(columns=[c for c in rest.columns if c != "restaurant_id" and c in out.columns])
    out = out.merge(rest, on="restaurant_id", how="left")

    # (b) hour and peak-hour flag (19 to 21 inclusive)
    hour = pd.to_datetime(out["order_ts"]).dt.hour
    out["hour"] = hour
    out["is_peak"] = hour.between(19, 21).astype(int)

    # (c) cyclical encoding: 23:00 and 00:00 end up close together
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # (d) frequency encoding; a restaurant not seen in training gets 0
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)

    # (e) interaction (distance x rain) and a binned feature (distance band)
    out["is_rain"] = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * out["is_rain"]
    out["distance_band"] = pd.cut(out["distance_km"], bins=DISTANCE_BINS,
                                  labels=DISTANCE_LABELS).astype(object)
    return out


def make_preprocessor(linear):
    """Imputation + scaling + one-hot. linear=True uses drop='first' (full-rank design)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES)],
                             remainder="drop")


def make_pipeline(model, freq_counts, linear):
    """build_features -> preprocessing -> model (the object we save with joblib)."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])