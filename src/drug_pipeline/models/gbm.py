"""Gradient-boosted trees for ln(IC50) regression."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


class GBMRegressor:
    """Thin wrapper around scikit-learn's histogram gradient booster.

    Histogram boosting scales to the full GDSC matrix (hundreds of thousands of
    rows x ~2.3k features) far better than the classic ``GradientBoostingRegressor``
    while remaining a true gradient-boosting model.
    """

    name = "gbm"

    def __init__(
        self,
        learning_rate: float = 0.05,
        max_iter: int = 500,
        max_depth: int | None = None,
        max_leaf_nodes: int = 63,
        l2_regularization: float = 1.0,
        early_stopping: bool = True,
        random_state: int = 42,
    ):
        self.model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            early_stopping=early_stopping,
            validation_fraction=0.1 if early_stopping else None,
            n_iter_no_change=20,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBMRegressor":
        logger.info("Training GBM on %d samples x %d features", *X.shape)
        self.model.fit(X, y)
        logger.info("GBM trained (%d boosting iterations)", self.model.n_iter_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info("Saved GBM -> %s", path)

    @classmethod
    def load(cls, path: Path) -> "GBMRegressor":
        obj = cls()
        obj.model = joblib.load(path)
        return obj
