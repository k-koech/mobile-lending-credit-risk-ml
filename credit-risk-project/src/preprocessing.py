"""Data loading, validation, splitting, and preprocessing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.datasets import (
    KAGGLE_CATEGORICAL_COLUMNS,
    KAGGLE_EXPECTED_COLUMNS,
    KAGGLE_ID,
    KAGGLE_TARGET,
)


SEED = 42


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the source CSV into a DataFrame."""

    return pd.read_csv(path)


def validate_dataset(df: pd.DataFrame) -> None:
    """Perform fast structural validation before modeling."""

    missing_columns = [column for column in KAGGLE_EXPECTED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    extra_columns = [column for column in df.columns if column not in KAGGLE_EXPECTED_COLUMNS]
    if extra_columns:
        raise ValueError(f"Unexpected columns found: {extra_columns}")

    if df[KAGGLE_ID].isna().any():
        raise ValueError("borrower_id contains missing values")

    if df[KAGGLE_ID].duplicated().any():
        raise ValueError("borrower_id contains duplicate values")

    target_values = set(df[KAGGLE_TARGET].dropna().unique().tolist())
    if not target_values.issubset({0, 1}):
        raise ValueError("default target must contain only 0 and 1 values")


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes and keep only modeling-safe fields."""

    frame = df.copy()
    frame[KAGGLE_TARGET] = frame[KAGGLE_TARGET].astype(int)
    frame[KAGGLE_CATEGORICAL_COLUMNS] = frame[KAGGLE_CATEGORICAL_COLUMNS].astype("string")
    return frame


def split_data(
    df: pd.DataFrame,
    target_column: str = KAGGLE_TARGET,
    id_column: str = KAGGLE_ID,
    *,
    test_size: float = 0.2,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible stratified train/test split."""

    features = df.drop(columns=[target_column, id_column])
    target = df[target_column]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    return (
        x_train.reset_index(drop=True),
        x_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def identify_feature_columns(
    df: pd.DataFrame,
    *,
    target_column: str = KAGGLE_TARGET,
    id_column: str = KAGGLE_ID,
    categorical_columns: Iterable[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature lists."""

    feature_columns = [column for column in df.columns if column not in {target_column, id_column}]
    provided_categorical = list(categorical_columns or [])
    categorical_features = [column for column in provided_categorical if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_features]
    return numeric_columns, categorical_features


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a version-tolerant one-hot encoder."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


def cast_to_float32(values):
    """Convert transformed arrays to float32 to reduce memory pressure."""

    if hasattr(values, "astype"):
        return values.astype(np.float32, copy=False)
    return np.asarray(values, dtype=np.float32)


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Fit numeric and categorical preprocessing in a single estimator.

    imblearn.Pipeline does not allow a nested Pipeline as an intermediate step,
    so this wrapper keeps preprocessing as one transformer while still
    preserving feature names and float32 output.
    """

    def __init__(self, numeric_columns: Iterable[str], categorical_columns: Iterable[str]):
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns

    def _build_column_transformer(self) -> ColumnTransformer:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", make_one_hot_encoder()),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, list(self.numeric_columns)),
                ("categorical", categorical_pipeline, list(self.categorical_columns)),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    def fit(self, X, y=None):
        self.column_transformer_ = self._build_column_transformer()
        self.column_transformer_.fit(X, y)
        return self

    def transform(self, X):
        transformed = self.column_transformer_.transform(X)
        return cast_to_float32(transformed)

    def get_feature_names_out(self, input_features=None):
        return self.column_transformer_.get_feature_names_out(input_features)


def build_preprocessor(numeric_columns: Iterable[str], categorical_columns: Iterable[str]) -> TabularPreprocessor:
    """Build the preprocessing transformer used by every model."""

    return TabularPreprocessor(numeric_columns, categorical_columns)
