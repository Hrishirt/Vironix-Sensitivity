"""Dimensionality reduction of gene expression via standardisation + PCA."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


@dataclass
class ExpressionReducer:
    """Standard-scale genes then project to a PCA subspace.

    Fitted on training cell lines only and reused (saved/loaded) at inference.
    """

    n_components: int
    scaler: StandardScaler
    pca: PCA
    gene_columns: list[str]

    @classmethod
    def fit(cls, expression: pd.DataFrame, n_components: int, seed: int = 42) -> "ExpressionReducer":
        gene_columns = list(expression.columns)
        n_samples, n_features = expression.shape
        # PCA cannot extract more components than min(n_samples, n_features).
        eff = int(min(n_components, n_samples - 1, n_features))
        if eff < n_components:
            logger.warning(
                "Requested %d PCA components but only %d are possible; using %d.",
                n_components,
                eff,
                eff,
            )
        scaler = StandardScaler()
        x = scaler.fit_transform(expression.values)
        pca = PCA(n_components=eff, random_state=seed)
        pca.fit(x)
        evr = float(pca.explained_variance_ratio_.sum())
        logger.info("PCA: %d genes -> %d comps (%.1f%% variance)", n_features, eff, 100 * evr)
        return cls(n_components=eff, scaler=scaler, pca=pca, gene_columns=gene_columns)

    def transform(self, expression: pd.DataFrame) -> pd.DataFrame:
        """Project an expression matrix into PCA space (index preserved)."""
        x = expression.reindex(columns=self.gene_columns)
        x = x.fillna(0.0).values
        x = self.scaler.transform(x)
        comps = self.pca.transform(x)
        cols = [f"{S.PCA_PREFIX}{i}" for i in range(self.n_components)]
        return pd.DataFrame(comps, index=expression.index, columns=cols)

    def fit_transform(self, expression: pd.DataFrame, n_components: int, seed: int = 42):
        reducer = self.fit(expression, n_components, seed)
        return reducer, reducer.transform(expression)

    # ---- gene attribution ----
    def gene_loadings(self) -> pd.DataFrame:
        """Component x gene loading matrix (for mapping PC SHAP back to genes)."""
        return pd.DataFrame(
            self.pca.components_,
            index=[f"{S.PCA_PREFIX}{i}" for i in range(self.n_components)],
            columns=self.gene_columns,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved ExpressionReducer -> %s", path)

    @staticmethod
    def load(path: Path) -> "ExpressionReducer":
        return joblib.load(path)


def fit_pca(expression: pd.DataFrame, n_components: int, seed: int = 42):
    """Convenience: fit reducer and return (reducer, transformed_df)."""
    reducer = ExpressionReducer.fit(expression, n_components, seed)
    return reducer, reducer.transform(expression)
