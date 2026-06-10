"""Assemble the model-ready feature matrix.

Input  = PCA gene features (per cell line) + Morgan fingerprints (per drug)
Target = ln(IC50) per (cell line, drug) screen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureMatrix:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    groups: np.ndarray  # cosmic_id per row (for grouped/held-out splits)
    meta: pd.DataFrame  # [cosmic_id, cell_line_name, drug_id, drug_name]
    pca_columns: list[str]
    fp_columns: list[str]


def build_feature_matrix(
    response: pd.DataFrame,
    pca_features: pd.DataFrame,
    fp_features: pd.DataFrame,
) -> FeatureMatrix:
    """Join response rows to gene-PCA and fingerprint features.

    Rows lacking either a cell-line expression profile or a drug fingerprint are
    dropped.
    """
    pca_cols = list(pca_features.columns)
    fp_cols = list(fp_features.columns)

    df = response.copy()
    df = df.merge(pca_features, left_on=S.COSMIC_ID, right_index=True, how="inner")
    df = df.merge(fp_features, left_on=S.DRUG_ID, right_index=True, how="inner")

    if df.empty:
        raise ValueError(
            "Feature join produced no rows. Check that cosmic_id / drug_id keys "
            "align across response, expression and fingerprint tables."
        )

    feature_names = pca_cols + fp_cols
    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df[S.LN_IC50].to_numpy(dtype=np.float32)
    groups = df[S.COSMIC_ID].to_numpy()
    meta = df[[S.COSMIC_ID, S.CELL_LINE, S.DRUG_ID, S.DRUG_NAME]].reset_index(drop=True)

    logger.info(
        "Feature matrix: %d samples x %d features (%d PCA + %d fingerprint)",
        X.shape[0],
        X.shape[1],
        len(pca_cols),
        len(fp_cols),
    )
    return FeatureMatrix(
        X=X,
        y=y,
        feature_names=feature_names,
        groups=groups,
        meta=meta,
        pca_columns=pca_cols,
        fp_columns=fp_cols,
    )
