"""Tests for PCA reduction and feature assembly."""
from __future__ import annotations

import numpy as np
import pandas as pd

from drug_pipeline.data import schema as S
from drug_pipeline.data import synthetic
from drug_pipeline.features.assemble import build_feature_matrix
from drug_pipeline.features.expression import ExpressionReducer
from drug_pipeline.features.fingerprints import compute_fingerprints


def test_pca_reduces_dimensionality_and_caps_components():
    data = synthetic.generate(n_cell_lines=60, n_genes=400, seed=0)
    expr = data["expression"]
    reducer = ExpressionReducer.fit(expr, n_components=256, seed=0)
    # Cannot exceed n_samples - 1.
    assert reducer.n_components <= 59
    transformed = reducer.transform(expr)
    assert transformed.shape == (60, reducer.n_components)
    assert list(transformed.index) == list(expr.index)


def test_gene_loadings_shape():
    data = synthetic.generate(n_cell_lines=40, n_genes=200, seed=1)
    reducer = ExpressionReducer.fit(data["expression"], n_components=10, seed=1)
    loadings = reducer.gene_loadings()
    assert loadings.shape == (10, 200)


def test_build_feature_matrix_joins_correctly():
    data = synthetic.generate(n_cell_lines=50, n_genes=300, seed=2)
    reducer = ExpressionReducer.fit(data["expression"], n_components=16, seed=2)
    pca = reducer.transform(data["expression"])
    fp = compute_fingerprints(data["drugs"])

    fm = build_feature_matrix(data["response"], pca, fp)
    assert fm.X.shape[0] == len(fm.y) == len(fm.groups)
    assert fm.X.shape[1] == 16 + fp.shape[1]
    assert len(fm.pca_columns) == 16
    assert not np.isnan(fm.X).any()
