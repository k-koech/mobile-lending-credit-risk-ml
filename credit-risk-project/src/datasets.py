"""Dataset-specific loaders and schema validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


KAGGLE_TARGET = "default"
KAGGLE_ID = "borrower_id"
KAGGLE_CATEGORICAL_COLUMNS = ["county", "employment_status"]
KAGGLE_EXPECTED_COLUMNS = [
    "borrower_id",
    "age",
    "county",
    "employment_status",
    "monthly_income_kes",
    "income_volatility_index",
    "mobile_money_txn_count_30d",
    "mobile_money_inflow_30d_kes",
    "mobile_money_outflow_30d_kes",
    "wallet_balance_avg_kes",
    "num_active_digital_loans",
    "previous_loans_count",
    "late_payments_12m",
    "previous_default",
    "loan_amount_kes",
    "loan_tenure_days",
    "interest_rate_pct",
    "loan_to_income_ratio",
    "days_since_last_mobile_money_txn",
    KAGGLE_TARGET,
]

UCI_TARGET = "default payment next month"
UCI_ID = "ID"
UCI_CATEGORICAL_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE"]
UCI_EXPECTED_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    UCI_TARGET,
]


@dataclass(frozen=True)
class DatasetSpec:
    """Description of a dataset family and its schema."""

    name: str
    path: Path
    target_column: str
    id_column: str
    categorical_columns: list[str]
    expected_columns: list[str]


def kaggle_spec(project_root: Path, path_override: Path | None = None) -> DatasetSpec:
    """Return the kaggle dataset specification."""

    return DatasetSpec(
        name="kaggle",
        path=path_override
        if path_override is not None
        else project_root / "data" / "kaggle" / "kaggle_kenya_mobile_lending_credit_risk.csv",
        target_column=KAGGLE_TARGET,
        id_column=KAGGLE_ID,
        categorical_columns=KAGGLE_CATEGORICAL_COLUMNS,
        expected_columns=KAGGLE_EXPECTED_COLUMNS,
    )


def benchmark_spec(project_root: Path) -> DatasetSpec:
    """Return the benchmark dataset specification."""

    return DatasetSpec(
        name="benchmark",
        path=project_root / "data" / "benchmark" / "uci_default_credit_card_clients" / "default_of_credit_card_clients.xls",
        target_column=UCI_TARGET,
        id_column=UCI_ID,
        categorical_columns=UCI_CATEGORICAL_COLUMNS,
        expected_columns=UCI_EXPECTED_COLUMNS,
    )


def load_kaggle_dataset(path: str | Path) -> pd.DataFrame:
    """Load the kaggle Kenya mobile-lending dataset."""

    return pd.read_csv(path)


def load_uci_default_dataset(path: str | Path) -> pd.DataFrame:
    """Load the UCI Default of Credit Card Clients dataset from the official XLS file."""

    frame = pd.read_excel(path)
    if UCI_TARGET not in frame.columns:
        frame = pd.read_excel(path, header=0)
    frame.columns = [str(column).strip() for column in frame.columns]
    if UCI_TARGET not in frame.columns:
        raise ValueError("Could not read the UCI benchmark dataset headers")
    return frame


def validate_frame(df: pd.DataFrame, spec: DatasetSpec) -> None:
    """Check that a dataset matches the expected schema."""

    missing_columns = [column for column in spec.expected_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    extra_columns = [column for column in df.columns if column not in spec.expected_columns]
    if extra_columns:
        raise ValueError(f"Unexpected columns found: {extra_columns}")

    if df[spec.id_column].isna().any():
        raise ValueError(f"{spec.id_column} contains missing values")

    if df[spec.id_column].duplicated().any():
        raise ValueError(f"{spec.id_column} contains duplicate values")

    target_values = set(df[spec.target_column].dropna().unique().tolist())
    if spec.name == "kaggle" and not target_values.issubset({0, 1}):
        raise ValueError("Kaggle default target must contain only 0 and 1 values")
    if spec.name == "benchmark" and not target_values.issubset({0, 1}):
        raise ValueError("Benchmark default target must contain only 0 and 1 values")


def normalize_kaggle_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize kaggle data types."""

    frame = df.copy(deep=False)
    frame[KAGGLE_TARGET] = frame[KAGGLE_TARGET].astype("int8")
    frame[KAGGLE_CATEGORICAL_COLUMNS] = frame[KAGGLE_CATEGORICAL_COLUMNS].astype("category")
    return optimize_frame_types(frame)


def normalize_benchmark_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the benchmark dataset for model training."""

    frame = df.copy(deep=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    frame[UCI_TARGET] = frame[UCI_TARGET].astype("int8")
    frame[UCI_CATEGORICAL_COLUMNS] = frame[UCI_CATEGORICAL_COLUMNS].astype("category")
    return optimize_frame_types(frame)


def optimize_frame_types(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns and use compact categorical dtypes.

    This keeps the pipeline far more memory-friendly when the source dataset
    grows into the millions of rows.
    """

    frame = df.copy(deep=False)
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_integer_dtype(series):
            frame[column] = pd.to_numeric(series, downcast="integer")
            continue
        if pd.api.types.is_float_dtype(series):
            frame[column] = pd.to_numeric(series, downcast="float")
            continue
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            unique_count = series.nunique(dropna=True)
            unique_ratio = unique_count / max(len(series), 1)
            if unique_count <= 100 or unique_ratio <= 0.1:
                frame[column] = series.astype("category")
            else:
                frame[column] = series.astype("string")

    numeric_columns = frame.select_dtypes(include=["float64", "float32", "int64", "int32", "int16", "int8"]).columns
    for column in numeric_columns:
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = pd.to_numeric(frame[column], downcast="float")
        else:
            frame[column] = pd.to_numeric(frame[column], downcast="integer")

    return frame
