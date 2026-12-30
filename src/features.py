"""Feature engineering and preprocessing pipeline.

All preprocessing lives inside a scikit-learn ColumnTransformer so it is
fitted on training data only (no leakage) and reused at predict time.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["challan_amount_pkr", "amount_paid_pkr", "account_age_days",
           "minutes_since_prev_payment", "payments_last_hour",
           "students_paid_by_account_7d", "hours_to_refund_request",
           "hour", "is_night", "amount_ratio", "log_amount"]
CATEGORICAL = ["semester", "program", "fee_type", "payment_method",
               "channel"]
BOOLEAN = ["is_new_device", "challan_paid_before", "refund_requested"]
FEATURES = NUMERIC + CATEGORICAL + BOOLEAN


def add_features(df):
    """Add derived features; returns a copy, never mutates the input."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["hour"] = ts.dt.hour
    out["is_night"] = ((out["hour"] < 5) | (out["hour"] >= 23)).astype(int)
    out["amount_ratio"] = (out["amount_paid_pkr"]
                           / out["challan_amount_pkr"].replace(0, np.nan))
    out["log_amount"] = np.log1p(out["amount_paid_pkr"])
    for col in BOOLEAN:
        out[col] = out[col].astype(int)
    return out


def build_preprocessor():
    """Scaling for numeric, one-hot for categorical, passthrough bool."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL),
        ("bool", "passthrough", BOOLEAN),
    ])
