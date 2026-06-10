"""SHAP explanations that attribute predictions to genes and drug features.

The model consumes PCA gene components + Morgan fingerprint bits. SHAP values
are computed in that feature space, then PCA-component attributions are projected
back onto individual genes via the PCA loading matrix so explanations are
biologically interpretable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureContribution:
    name: str
    value: float | None
    shap: float

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "value": (None if self.value is None else float(self.value)),
            "shap": float(self.shap),
        }


@dataclass
class Explanation:
    base_value: float
    prediction: float
    top_genes: list[FeatureContribution] = field(default_factory=list)
    top_drug_features: list[FeatureContribution] = field(default_factory=list)
    top_pca_components: list[FeatureContribution] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "base_value": float(self.base_value),
            "prediction": float(self.prediction),
            "top_genes": [c.as_dict() for c in self.top_genes],
            "top_drug_features": [c.as_dict() for c in self.top_drug_features],
            "top_pca_components": [c.as_dict() for c in self.top_pca_components],
        }


class ShapExplainer:
    """Wraps a SHAP explainer and maps attributions to genes / drug features."""

    def __init__(
        self,
        model,
        background: np.ndarray,
        feature_names: list[str],
        pca_columns: list[str],
        fp_columns: list[str],
        gene_loadings: pd.DataFrame | None = None,
    ):
        import shap

        self.feature_names = feature_names
        self.pca_columns = pca_columns
        self.fp_columns = fp_columns
        self.n_pca = len(pca_columns)
        self.gene_loadings = gene_loadings  # index=pca comp, columns=gene__*

        # Prefer the exact, fast TreeExplainer; fall back to model-agnostic.
        self._predict = getattr(model, "predict", model)
        try:
            self._explainer = shap.TreeExplainer(
                model.model if hasattr(model, "model") else model,
                data=background,
                feature_perturbation="interventional",
            )
            self._mode = "tree"
        except Exception as exc:  # pragma: no cover
            logger.warning("TreeExplainer unavailable (%s); using model-agnostic.", exc)
            masker = shap.maskers.Independent(background, max_samples=min(100, len(background)))
            self._explainer = shap.Explainer(self._predict, masker)
            self._mode = "agnostic"
        logger.info("SHAP explainer ready (mode=%s)", self._mode)

    def _shap_values(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (shap_values[n_features], base_value) for a single row."""
        if self._mode == "tree":
            sv = self._explainer.shap_values(x)
            sv = np.asarray(sv)
            base = self._explainer.expected_value
        else:
            exp = self._explainer(x)
            sv = np.asarray(exp.values)
            base = exp.base_values
        sv = sv.reshape(-1) if sv.ndim == 1 else sv[0]
        base_val = float(np.ravel(base)[0]) if np.ndim(base) else float(base)
        return sv, base_val

    def explain(self, x_row: np.ndarray, top_k: int = 10) -> Explanation:
        """Explain one feature vector; returns top genes & drug features."""
        x = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
        sv, base = self._shap_values(x)
        x_flat = x.reshape(-1)

        pca_sv = sv[: self.n_pca]
        fp_sv = sv[self.n_pca :]

        # Top PCA components.
        pca_order = np.argsort(-np.abs(pca_sv))[:top_k]
        top_pca = [
            FeatureContribution(self.pca_columns[i], float(x_flat[i]), float(pca_sv[i]))
            for i in pca_order
        ]

        # Top drug (fingerprint) bits.
        fp_order = np.argsort(-np.abs(fp_sv))[:top_k]
        top_fp = [
            FeatureContribution(self.fp_columns[i], float(x_flat[self.n_pca + i]), float(fp_sv[i]))
            for i in fp_order
        ]

        # Project PCA SHAP onto genes: gene_attr = sum_c shap_c * loading_{c,gene}.
        top_genes: list[FeatureContribution] = []
        if self.gene_loadings is not None:
            gene_attr = pca_sv @ self.gene_loadings.values  # (n_genes,)
            gene_order = np.argsort(-np.abs(gene_attr))[:top_k]
            gene_names = list(self.gene_loadings.columns)
            top_genes = [
                FeatureContribution(
                    gene_names[i].replace(S.GENE_PREFIX, ""),
                    None,  # no meaningful single value after PCA projection
                    float(gene_attr[i]),
                )
                for i in gene_order
            ]

        return Explanation(
            base_value=base,
            prediction=float(base + sv.sum()),
            top_genes=top_genes,
            top_drug_features=top_fp,
            top_pca_components=top_pca,
        )


def make_background(X: np.ndarray, size: int = 100, seed: int = 42) -> np.ndarray:
    """Sample a background set for SHAP from the training matrix."""
    rng = np.random.default_rng(seed)
    if len(X) <= size:
        return X.astype(np.float32)
    idx = rng.choice(len(X), size=size, replace=False)
    return X[idx].astype(np.float32)


def save_background(background: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, background)


def load_background(path: Path) -> np.ndarray:
    return np.load(path)
