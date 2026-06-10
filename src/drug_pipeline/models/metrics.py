"""Regression metrics for drug-sensitivity prediction."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score


@dataclass
class RegressionMetrics:
    pearson: float
    rmse: float
    r2: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"Pearson={self.pearson:.4f}  RMSE={self.rmse:.4f}  "
            f"R2={self.r2:.4f}  (n={self.n})"
        )


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """Compute Pearson r, RMSE and R^2 between truth and prediction."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.size < 2:
        raise ValueError("Need at least 2 samples to compute metrics.")

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    # Pearson is undefined if either vector is constant.
    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        pearson = 0.0
    else:
        pearson = float(pearsonr(y_true, y_pred)[0])
    return RegressionMetrics(pearson=pearson, rmse=rmse, r2=r2, n=int(y_true.size))
