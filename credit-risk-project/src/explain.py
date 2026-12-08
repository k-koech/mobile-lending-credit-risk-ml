"""Model explainability helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def logistic_coefficients(model, feature_names: list[str]) -> pd.DataFrame:
    """Return signed logistic regression coefficients."""

    coefficients = model.coef_.ravel()
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }
    )
    return frame.sort_values("absolute_coefficient", ascending=False).reset_index(drop=True)


def tree_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Return tree-based feature importances."""

    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ValueError("Model does not expose feature_importances_")

    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_feature_importance(
    fitted_pipeline,
    x_test,
    y_test,
    feature_names: list[str],
    *,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance on the holdout set."""

    result = permutation_importance(
        fitted_pipeline,
        x_test,
        y_test,
        n_repeats=10,
        random_state=random_state,
        scoring=scoring,
    )
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def save_feature_importance(frame: pd.DataFrame, output_path: str | Path) -> None:
    """Persist feature importance rankings."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

