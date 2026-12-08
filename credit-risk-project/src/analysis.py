"""Kaggle dataset descriptive analysis for Chapter 4."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.datasets import (
    KAGGLE_CATEGORICAL_COLUMNS,
    KAGGLE_ID,
    KAGGLE_TARGET,
    load_kaggle_dataset,
    normalize_kaggle_frame,
    kaggle_spec,
    validate_frame,
)
from src.features import engineer_features


LOGGER = logging.getLogger("credit_risk_project.analysis")


NUMERIC_COLUMNS_FOR_CHAPTER4 = [
    "age",
    "monthly_income_kes",
    "income_volatility_index",
    "loan_amount_kes",
    "loan_to_income_ratio",
    "mobile_money_txn_count_30d",
    "wallet_balance_avg_kes",
]

DISCRETE_COLUMNS_FOR_RATES = [
    "previous_default",
    "num_active_digital_loans",
    "late_payments_12m",
]

CATEGORY_COLUMNS_FOR_RATES = [
    "employment_status",
    "county",
]


def _ensure_dirs(figures_dir: Path, tables_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)


def _save_table(frame: pd.DataFrame, output_path: Path) -> None:
    frame.to_csv(output_path, index=False)


def _plot_rate_table(frame: pd.DataFrame, label_column: str, title: str, output_path: Path, horizontal: bool = False) -> None:
    plt.figure(figsize=(10, max(4, 0.45 * len(frame))))
    if horizontal:
        plt.barh(frame[label_column].astype(str), frame["default_rate"], color="#1f77b4")
        plt.xlabel("Default rate")
        plt.ylabel(label_column.replace("_", " ").title())
    else:
        positions = list(range(len(frame)))
        plt.bar(positions, frame["default_rate"], color="#1f77b4")
        plt.xticks(positions, frame[label_column].astype(str), rotation=45, ha="right")
        plt.ylabel("Default rate")
        plt.xlabel(label_column.replace("_", " ").title())
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_boxplot(df: pd.DataFrame, feature: str, title: str, output_path: Path) -> None:
    default_group = df[df[KAGGLE_TARGET] == 1][feature].dropna()
    non_default_group = df[df[KAGGLE_TARGET] == 0][feature].dropna()

    plt.figure(figsize=(8, 5))
    plt.boxplot([non_default_group, default_group], tick_labels=["Non-default", "Default"], showfliers=False)
    plt.ylabel(feature.replace("_", " ").title())
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _category_default_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    summary = (
        df.groupby(column, dropna=False)[KAGGLE_TARGET]
        .agg(default_count="sum", total_count="count", default_rate="mean")
        .reset_index()
        .sort_values(["default_rate", "total_count"], ascending=[False, False])
    )
    summary["default_rate"] = summary["default_rate"].round(4)
    return summary


def _discrete_default_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    summary = (
        df.groupby(column, dropna=False)[KAGGLE_TARGET]
        .agg(default_count="sum", total_count="count", default_rate="mean")
        .reset_index()
        .sort_values(column)
    )
    summary["default_rate"] = summary["default_rate"].round(4)
    return summary


def run_kaggle_descriptive_analysis(project_root: Path) -> None:
    """Generate Chapter 4 descriptive outputs for the kaggle dataset."""

    spec = kaggle_spec(project_root)
    figures_dir = project_root / "results" / "figures"
    tables_dir = project_root / "results" / "tables"
    _ensure_dirs(figures_dir, tables_dir)

    frame = normalize_kaggle_frame(load_kaggle_dataset(spec.path))
    validate_frame(frame, spec)
    frame = engineer_features(frame)

    overall = pd.DataFrame(
        [
            {
                "rows": len(frame),
                "defaults": int(frame[KAGGLE_TARGET].sum()),
                "non_defaults": int((1 - frame[KAGGLE_TARGET]).sum()),
                "default_rate": round(frame[KAGGLE_TARGET].mean(), 4),
            }
        ]
    )
    _save_table(overall, tables_dir / "kaggle_overall_default_rate.csv")

    categorical_tables = {}
    for column in CATEGORY_COLUMNS_FOR_RATES:
        table = _category_default_table(frame, column)
        categorical_tables[column] = table
        _save_table(table, tables_dir / f"kaggle_default_by_{column}.csv")
        _plot_rate_table(
            table,
            column,
            f"Default Rate by {column.replace('_', ' ').title()}",
            figures_dir / f"kaggle_default_by_{column}.png",
            horizontal=True,
        )

    for column in DISCRETE_COLUMNS_FOR_RATES:
        table = _discrete_default_table(frame, column)
        _save_table(table, tables_dir / f"kaggle_default_by_{column}.csv")
        _plot_rate_table(
            table,
            column,
            f"Default Rate by {column.replace('_', ' ').title()}",
            figures_dir / f"kaggle_default_by_{column}.png",
        )

    numeric_summary = (
        frame.groupby(KAGGLE_TARGET)[NUMERIC_COLUMNS_FOR_CHAPTER4]
        .agg(["mean", "median", "std"])
        .round(2)
    )
    numeric_summary.columns = ["_".join(column).strip("_") for column in numeric_summary.columns.to_flat_index()]
    numeric_summary = numeric_summary.reset_index()
    _save_table(numeric_summary, tables_dir / "kaggle_numeric_summary_by_default.csv")

    correlation = frame[[KAGGLE_TARGET] + NUMERIC_COLUMNS_FOR_CHAPTER4].corr(numeric_only=True)[KAGGLE_TARGET]
    correlation = correlation.drop(labels=[KAGGLE_TARGET]).sort_values(key=lambda s: s.abs(), ascending=False)
    correlation_table = correlation.reset_index()
    correlation_table.columns = ["feature", "correlation_with_default"]
    correlation_table["correlation_with_default"] = correlation_table["correlation_with_default"].round(4)
    _save_table(correlation_table, tables_dir / "kaggle_correlation_with_default.csv")

    for feature in NUMERIC_COLUMNS_FOR_CHAPTER4:
        _plot_boxplot(
            frame,
            feature,
            f"{feature.replace('_', ' ').title()} by Default Status",
            figures_dir / f"kaggle_{feature}_by_default_boxplot.png",
        )

    LOGGER.info("Saved kaggle descriptive outputs to %s and %s", figures_dir, tables_dir)
