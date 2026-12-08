"""Feature engineering for the kaggle Kenya mobile-lending dataset."""

from __future__ import annotations

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create stable, leakage-safe derived features.

    The transformations only use information available at scoring time.
    """

    frame = df.copy(deep=False)

    frame["net_mobile_flow_30d_kes"] = (
        frame["mobile_money_inflow_30d_kes"] - frame["mobile_money_outflow_30d_kes"]
    )
    frame["mobile_activity_per_day"] = frame["mobile_money_txn_count_30d"] / (
        frame["days_since_last_mobile_money_txn"] + 1.0
    )
    frame["loan_pressure_index"] = frame["loan_amount_kes"] / (
        frame["monthly_income_kes"] + 1.0
    )
    frame["wallet_buffer_ratio"] = frame["wallet_balance_avg_kes"] / (
        frame["loan_amount_kes"] + 1.0
    )

    numeric_columns = [
        "net_mobile_flow_30d_kes",
        "mobile_activity_per_day",
        "loan_pressure_index",
        "wallet_buffer_ratio",
    ]
    frame[numeric_columns] = frame[numeric_columns].replace([float("inf"), float("-inf")], 0.0).fillna(0.0)

    return frame
