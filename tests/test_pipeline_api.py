"""End-to-end integration: train on synthetic data, then serve via the API."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def trained_manifest():
    from drug_pipeline.pipeline.train import run_training

    # Synthetic mode + unreachable DB are set by the session env fixture.
    return run_training(test_fraction=0.25, seed=7, seed_db=False)


def test_training_produces_reasonable_metrics(trained_manifest):
    metrics = trained_manifest["metrics"]
    assert "gbm" in metrics and "mlp" in metrics
    # Synthetic data has genuine signal; both models should beat chance.
    assert metrics["gbm"]["pearson"] > 0.3
    assert metrics["mlp"]["pearson"] > 0.2
    assert trained_manifest["n_features"] == trained_manifest["pca_components"] + 2048


def test_service_predict(trained_manifest):
    from drug_pipeline.api.service import InferenceService

    svc = InferenceService()
    cell = svc.list_cell_lines()[0]
    smiles = "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"  # Erlotinib
    result = svc.predict(cell, smiles, model="gbm", drug_name="Erlotinib")

    assert result["sensitivity"] in {"sensitive", "resistant"}
    assert result["predicted_ic50_um"] > 0
    assert len(result["top_genes"]) > 0
    assert len(result["top_drug_features"]) > 0
    assert isinstance(result["summary"], str) and len(result["summary"]) > 0


def test_api_predict_endpoint(trained_manifest):
    from drug_pipeline.api.main import app
    from drug_pipeline.api.service import InferenceService, get_service

    svc = InferenceService()
    cell = svc.list_cell_lines()[0]

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200

        resp = client.post(
            "/predict",
            json={
                "cell_line": cell,
                "smiles": "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
                "model": "mlp",
                "drug_name": "Erlotinib",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["sensitivity"] in {"sensitive", "resistant"}
        assert body["model"] == "mlp"


def test_api_unknown_cell_line_returns_404(trained_manifest):
    from drug_pipeline.api.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"cell_line": "___nope___", "smiles": "CCO"},
        )
        assert resp.status_code == 404
