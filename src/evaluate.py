"""Regression and classification metric helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return MAE, RMSE, and R-squared."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def classification_metrics(
    y_true,
    y_pred,
    *,
    positive_label: int = 1,
) -> dict[str, float]:
    """Return metrics for a selected positive class."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, pos_label=positive_label, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, pos_label=positive_label, zero_division=0
        ),
        "F1": f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
    }

