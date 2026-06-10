"""End-to-end training pipeline.

Steps
-----
1. Prepare data (real GDSC or synthetic).
2. Split into train/test by *cell line* (held-out cell lines -> no leakage).
3. Fit PCA on training expression only; transform all.
4. Compute Morgan fingerprints for all drugs.
5. Assemble feature matrices (PCA genes + fingerprints).
6. Train GBM and PyTorch MLP to predict ln(IC50).
7. Evaluate (Pearson, RMSE, R2) on held-out cell lines.
8. Persist all artifacts + manifest; optionally seed Postgres.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from drug_pipeline.config import get_settings
from drug_pipeline.data import schema as S
from drug_pipeline.explain.shap_explain import make_background, save_background
from drug_pipeline.features.assemble import build_feature_matrix
from drug_pipeline.features.expression import ExpressionReducer
from drug_pipeline.features.fingerprints import compute_fingerprints
from drug_pipeline.logging_conf import get_logger
from drug_pipeline.models.gbm import GBMRegressor
from drug_pipeline.models.metrics import evaluate
from drug_pipeline.models.mlp import MLPRegressor
from drug_pipeline.pipeline.artifacts import ArtifactPaths, save_manifest
from drug_pipeline.pipeline.prepare import prepare

logger = get_logger(__name__)


def _split_cell_lines(
    cosmic_ids: np.ndarray, test_fraction: float, seed: int
) -> tuple[set[int], set[int]]:
    """Partition unique cell lines into train/test sets."""
    rng = np.random.default_rng(seed)
    unique = np.unique(cosmic_ids)
    rng.shuffle(unique)
    n_test = max(1, int(len(unique) * test_fraction))
    test = set(int(c) for c in unique[:n_test])
    train = set(int(c) for c in unique[n_test:])
    return train, test


def run_training(
    test_fraction: float = 0.2,
    seed: int | None = None,
    seed_db: bool = True,
) -> dict:
    """Execute the full pipeline and return the metrics/manifest dict."""
    settings = get_settings()
    settings.ensure_dirs()
    seed = seed if seed is not None else settings.random_seed
    paths = ArtifactPaths.default()

    # 1. Data
    data = prepare()
    response, drugs, expression = data.response, data.drugs, data.expression

    # 2. Split by cell line
    train_cl, test_cl = _split_cell_lines(
        response[S.COSMIC_ID].to_numpy(), test_fraction, seed
    )
    logger.info("Cell-line split: %d train / %d test", len(train_cl), len(test_cl))

    train_expr = expression.loc[expression.index.isin(train_cl)]

    # 3. PCA on training cell lines only
    reducer = ExpressionReducer.fit(train_expr, settings.pca_components, seed)
    pca_all = reducer.transform(expression)

    # 4. Fingerprints
    fp = compute_fingerprints(drugs)

    # 5. Assemble; then split rows by cell line
    full = build_feature_matrix(response, pca_all, fp)
    is_train = np.array([int(c) in train_cl for c in full.groups])
    is_test = ~is_train

    X_tr, y_tr = full.X[is_train], full.y[is_train]
    X_te, y_te = full.X[is_test], full.y[is_test]
    logger.info("Train rows=%d | Test rows=%d", len(X_tr), len(X_te))

    # 6. Train models
    gbm = GBMRegressor(random_state=seed).fit(X_tr, y_tr)
    mlp = MLPRegressor(seed=seed).fit(X_tr, y_tr)

    # 7. Evaluate on held-out cell lines
    metrics = {}
    for name, model in (("gbm", gbm), ("mlp", mlp)):
        m = evaluate(y_te, model.predict(X_te))
        metrics[name] = m.as_dict()
        logger.info("[%s] held-out: %s", name.upper(), m)

    # Sensitivity threshold = median training ln(IC50) unless overridden.
    threshold = (
        settings.sensitivity_lnic50_threshold
        if settings.sensitivity_lnic50_threshold is not None
        else float(np.median(y_tr))
    )

    # 8. Persist artifacts
    reducer.save(paths.reducer)
    gbm.save(paths.gbm)
    mlp.save(paths.mlp)
    expression.to_parquet(paths.expression)
    reducer.gene_loadings().to_parquet(paths.gene_loadings)
    drugs.to_csv(paths.drugs, index=False)
    response[[S.COSMIC_ID, S.CELL_LINE]].drop_duplicates().to_csv(
        paths.cellline_map, index=False
    )
    save_background(make_background(X_tr, size=100, seed=seed), paths.background)

    manifest = {
        "version": "0.1.0",
        "seed": seed,
        "use_synthetic_data": settings.use_synthetic_data,
        "pca_components": reducer.n_components,
        "morgan_radius": settings.morgan_radius,
        "morgan_nbits": settings.morgan_nbits,
        "feature_names": full.feature_names,
        "pca_columns": full.pca_columns,
        "fp_columns": full.fp_columns,
        "n_features": len(full.feature_names),
        "threshold_ln_ic50": threshold,
        "n_train_rows": int(len(X_tr)),
        "n_test_rows": int(len(X_te)),
        "n_train_cell_lines": len(train_cl),
        "n_test_cell_lines": len(test_cl),
        "metrics": metrics,
    }
    save_manifest(paths, manifest)
    logger.info("Artifacts written to %s", paths.root)

    # Optional: seed Postgres reference tables.
    if seed_db:
        try:
            from drug_pipeline.db.repository import upsert_reference_data
            from drug_pipeline.db.session import init_db

            if init_db():
                cl = response[[S.COSMIC_ID, S.CELL_LINE]].drop_duplicates()
                upsert_reference_data(cl, drugs)
        except Exception as exc:  # DB optional
            logger.warning("Skipping DB seed: %s", exc)

    return manifest


if __name__ == "__main__":  # pragma: no cover
    run_training()
