"""
Citations (open-source):
- NumPy: https://numpy.org/
- scikit-learn: https://scikit-learn.org/
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def compare_against_persistence_baseline(y_true: np.ndarray, y_pred: np.ndarray, persistence_pred: np.ndarray) -> dict:
    model_metrics = compute_regression_metrics(y_true, y_pred)
    baseline_metrics = compute_regression_metrics(y_true, persistence_pred)
    return {
        "model": model_metrics,
        "baseline": baseline_metrics,
        "improvement_mae": baseline_metrics["mae"] - model_metrics["mae"],
        "improvement_rmse": baseline_metrics["rmse"] - model_metrics["rmse"],
    }
