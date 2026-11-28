from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def calculate_regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "RMSE": calculate_rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }

def absolute_error_quantile(y_true, y_pred, quantile: float = 0.90) -> float:
    """Quantil do erro absoluto no holdout; nao e intervalo de confianca formal."""
    if not 0 < quantile < 1:
        raise ValueError("quantile deve estar entre 0 e 1.")
    errors = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    return float(np.quantile(errors, quantile))
