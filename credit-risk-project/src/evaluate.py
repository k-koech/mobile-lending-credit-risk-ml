"""Evaluation and artifact-writing utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _iter_batches(frame, batch_size: int):
    """Yield contiguous slices from a feature matrix or DataFrame."""

    total_rows = len(frame)
    for start in range(0, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        if hasattr(frame, "iloc"):
            yield frame.iloc[start:end]
        else:
            yield frame[start:end]


def predict_proba_in_batches(estimator, features, batch_size: int | None = None) -> np.ndarray:
    """Generate probabilities without materializing an oversized prediction call."""

    if batch_size is None or len(features) <= batch_size:
        return estimator.predict_proba(features)[:, 1]

    chunks = [estimator.predict_proba(batch)[:, 1] for batch in _iter_batches(features, batch_size)]
    return np.concatenate(chunks)


def predict_in_batches(estimator, features, batch_size: int | None = None) -> np.ndarray:
    """Generate predictions without materializing an oversized prediction call."""

    if batch_size is None or len(features) <= batch_size:
        return estimator.predict(features)

    chunks = [estimator.predict(batch) for batch in _iter_batches(features, batch_size)]
    return np.concatenate(chunks)


def compute_metrics(y_true, y_pred, y_proba) -> dict[str, float]:
    """Compute the required classification metrics."""

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_proba)),
    }


def build_confusion_matrix(y_true, y_pred) -> list[list[int]]:
    """Return confusion matrix in JSON-friendly format."""

    matrix = confusion_matrix(y_true, y_pred)
    return matrix.astype(int).tolist()


def save_model_comparison(rows: Iterable[dict], output_path: str | Path) -> pd.DataFrame:
    """Save the model comparison table to CSV."""

    frame = pd.DataFrame(list(rows))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def evaluate_model(estimator, x_test, y_test, *, batch_size: int | None = None) -> tuple[dict[str, float], list[list[int]], np.ndarray]:
    """Evaluate a fitted estimator on the untouched test split."""

    probabilities = predict_proba_in_batches(estimator, x_test, batch_size=batch_size)
    predictions = predict_in_batches(estimator, x_test, batch_size=batch_size)
    metrics = compute_metrics(y_test, predictions, probabilities)
    confusion = build_confusion_matrix(y_test, predictions)
    return metrics, confusion, probabilities


def save_confusion_matrices(matrices: dict[str, list[list[int]]], output_path: str | Path) -> None:
    """Persist confusion matrices as JSON."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(matrices, indent=2), encoding="utf-8")


def save_roc_curve_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], output_path: str | Path) -> None:
    """Write a multi-model ROC curve plot."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 7))
    for model_name, (fpr, tpr) in curves.items():
        plt.plot(fpr, tpr, linewidth=2, label=model_name)
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def save_confusion_matrix_plot(matrices: dict[str, list[list[int]]], output_path: str | Path) -> None:
    """Write a grid of confusion matrices for the evaluated models."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    model_names = list(matrices.keys())
    count = len(model_names)
    cols = 2
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows))
    axes = np.array(axes).reshape(-1)

    for axis, model_name in zip(axes, model_names):
        matrix = np.array(matrices[model_name])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(model_name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, str(value), ha="center", va="center", color="black")

    for axis in axes[len(model_names):]:
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()
