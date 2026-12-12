"""Data loading, splitting and the sklearn preprocessing pipeline.

Leakage policy: every *learned* transformation (imputation medians, scaling
statistics, one-hot categories) lives inside a sklearn Pipeline and is fitted on
the training split only. Validation/test data are only ever transformed.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

EXPECTED_COLUMNS = [
    "id", "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi",
    "smoking_status", "stroke",
]


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Load the raw Kaggle CSV ('N/A' in `bmi` becomes NaN)."""
    df = pd.read_csv(path, na_values=["N/A", "NA", ""])
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if the dataframe does not match the Kaggle schema."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if not set(df[C.TARGET].dropna().unique()) <= {0, 1}:
        raise ValueError("Target column must be binary (0/1)")


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with `age_group` (4 groups) and `age_group_alt` (3 groups)."""
    out = df.copy()
    out[C.SENSITIVE_AGE] = pd.cut(
        out["age"], bins=C.AGE_BINS, labels=C.AGE_LABELS, right=False
    ).astype(str)
    out[C.SENSITIVE_AGE_ALT] = pd.cut(
        out["age"], bins=C.AGE_BINS_ALT, labels=C.AGE_LABELS_ALT, right=False
    ).astype(str)
    return out


def split_data(df: pd.DataFrame, random_state: int = C.RANDOM_STATE):
    """60/20/20 split, stratified by (stroke x age_group).

    Stratifying on the joint key keeps the scarce positives of every age group
    in each split (e.g. the 8 positives of the '<40' group). The original
    distribution is preserved in validation and test (no resampling there).
    Returns (train, val, test) dataframes that still contain the sensitive
    columns and `id`.
    """
    df = add_age_group(df)
    key = df[C.TARGET].astype(str) + "_" + df[C.SENSITIVE_AGE]
    train_val, test = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=key, random_state=random_state
    )
    key_tv = train_val[C.TARGET].astype(str) + "_" + train_val[C.SENSITIVE_AGE]
    train, val = train_test_split(
        train_val,
        test_size=C.VAL_SIZE / (C.TRAIN_SIZE + C.VAL_SIZE),
        stratify=key_tv,
        random_state=random_state,
    )
    return train.copy(), val.copy(), test.copy()


def feature_columns(include_gender: bool = True, include_age: bool = True):
    """Model input columns. `id` is never a feature."""
    numeric = [c for c in C.NUMERIC_FEATURES if include_age or c != "age"]
    categorical = [c for c in C.CATEGORICAL_FEATURES if include_gender or c != "gender"]
    return numeric, list(C.BINARY_FEATURES), categorical


def build_preprocessor(include_gender: bool = True, include_age: bool = True) -> ColumnTransformer:
    """ColumnTransformer: median-impute(+missing indicator)+scale numerics,
    pass binaries, one-hot categoricals (`Unknown` smoking stays a category)."""
    numeric, binary, categorical = feature_columns(include_gender, include_age)
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric),
            ("bin", "passthrough", binary),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical),
        ],
        verbose_feature_names_out=False,
    )


def model_input(df: pd.DataFrame, include_gender: bool = True, include_age: bool = True) -> pd.DataFrame:
    """Select only model features (drops id, target and derived sensitive columns)."""
    n, b, c = feature_columns(include_gender, include_age)
    return df[n + b + c]
