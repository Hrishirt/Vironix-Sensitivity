"""Tests for regression metrics."""
from __future__ import annotations

import numpy as np

from drug_pipeline.models.metrics import evaluate


def test_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = evaluate(y, y)
    assert m.rmse == 0.0
    assert abs(m.pearson - 1.0) < 1e-9
    assert abs(m.r2 - 1.0) < 1e-9
    assert m.n == 4


def test_constant_prediction_pearson_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([2.5, 2.5, 2.5, 2.5])
    m = evaluate(y, pred)
    assert m.pearson == 0.0
    assert m.rmse > 0
