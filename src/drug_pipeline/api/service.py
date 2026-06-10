"""Inference service: loads artifacts and serves predictions + explanations."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from drug_pipeline.config import get_settings
from drug_pipeline.data import schema as S
from drug_pipeline.explain.shap_explain import ShapExplainer, load_background
from drug_pipeline.features.expression import ExpressionReducer
from drug_pipeline.features.fingerprints import smiles_to_fingerprint
from drug_pipeline.llm.summarizer import SummaryInput, summarize
from drug_pipeline.logging_conf import get_logger
from drug_pipeline.models.gbm import GBMRegressor
from drug_pipeline.models.mlp import MLPRegressor
from drug_pipeline.pipeline.artifacts import ArtifactPaths, load_manifest

logger = get_logger(__name__)


class ArtifactsNotFound(RuntimeError):
    pass


class InferenceService:
    """Holds all artifacts in memory and answers prediction requests."""

    def __init__(self, paths: ArtifactPaths | None = None):
        self.paths = paths or ArtifactPaths.default()
        if not self.paths.manifest.exists():
            raise ArtifactsNotFound(
                f"No manifest at {self.paths.manifest}. Run training first "
                "(python -m drug_pipeline.pipeline.train)."
            )

        self.manifest = load_manifest(self.paths)
        self.reducer: ExpressionReducer = ExpressionReducer.load(self.paths.reducer)
        self.gbm = GBMRegressor.load(self.paths.gbm)
        self.mlp = MLPRegressor.load(self.paths.mlp)

        self.expression = pd.read_parquet(self.paths.expression)
        self.gene_loadings = pd.read_parquet(self.paths.gene_loadings)
        self.drugs = pd.read_csv(self.paths.drugs)
        cl_map = pd.read_csv(self.paths.cellline_map)
        # name (lowercased) -> cosmic_id, plus original-cased names for display.
        self.cell_name_to_cosmic = {
            str(r[S.CELL_LINE]).strip().lower(): int(r[S.COSMIC_ID])
            for _, r in cl_map.iterrows()
        }
        self.cell_line_names = sorted(
            {str(r[S.CELL_LINE]).strip() for _, r in cl_map.iterrows()}
        )

        # Drug annotation lookups (target / pathway) keyed by SMILES and name.
        self._drug_by_smiles: dict[str, dict] = {}
        self._drug_by_name: dict[str, dict] = {}
        for _, d in self.drugs.iterrows():
            info = {
                "drug_name": d.get(S.DRUG_NAME),
                "target": d.get(S.TARGET) if S.TARGET in self.drugs.columns else None,
                "target_pathway": (
                    d.get(S.TARGET_PATHWAY) if S.TARGET_PATHWAY in self.drugs.columns else None
                ),
            }
            if isinstance(d.get(S.SMILES), str):
                self._drug_by_smiles[d[S.SMILES]] = info
            if isinstance(d.get(S.DRUG_NAME), str):
                self._drug_by_name[str(d[S.DRUG_NAME]).strip().lower()] = info

        self.pca_columns = self.manifest["pca_columns"]
        self.fp_columns = self.manifest["fp_columns"]
        self.feature_names = self.manifest["feature_names"]
        self.threshold = float(self.manifest["threshold_ln_ic50"])

        background = load_background(self.paths.background)
        # SHAP explanations are served from the tree model (exact & fast).
        self.explainer = ShapExplainer(
            model=self.gbm,
            background=background,
            feature_names=self.feature_names,
            pca_columns=self.pca_columns,
            fp_columns=self.fp_columns,
            gene_loadings=self.gene_loadings,
        )
        logger.info(
            "InferenceService ready: %d cell lines, %d drugs, %d features",
            len(self.cell_name_to_cosmic),
            len(self.drugs),
            len(self.feature_names),
        )

    # ---- helpers ----
    def _pca_for_cell_line(self, cell_line: str) -> np.ndarray:
        key = cell_line.strip().lower()
        if key not in self.cell_name_to_cosmic:
            raise KeyError(f"Unknown cell line '{cell_line}'.")
        cosmic = self.cell_name_to_cosmic[key]
        if cosmic not in self.expression.index:
            raise KeyError(f"No expression profile for cell line '{cell_line}'.")
        row = self.expression.loc[[cosmic]]
        return self.reducer.transform(row).to_numpy(dtype=np.float32).reshape(-1)

    def _fingerprint(self, smiles: str) -> np.ndarray:
        fp = smiles_to_fingerprint(smiles)
        if fp is None:
            raise ValueError(f"Invalid SMILES: '{smiles}'.")
        return fp.astype(np.float32)

    def list_cell_lines(self) -> list[str]:
        return self.cell_line_names

    # ---- main entry ----
    def predict(
        self,
        cell_line: str,
        smiles: str,
        model: str = "gbm",
        drug_name: str | None = None,
        include_summary: bool = True,
        top_k: int = 10,
    ) -> dict:
        pca = self._pca_for_cell_line(cell_line)
        fp = self._fingerprint(smiles)
        x = np.concatenate([pca, fp]).reshape(1, -1).astype(np.float32)

        estimator = self.gbm if model == "gbm" else self.mlp
        ln_ic50 = float(estimator.predict(x)[0])
        ic50_um = float(math.exp(ln_ic50))
        sensitivity = "sensitive" if ln_ic50 < self.threshold else "resistant"

        explanation = self.explainer.explain(x, top_k=top_k)

        # Resolve drug annotation (target / pathway) by SMILES, then name.
        info = self._drug_by_smiles.get(smiles)
        if info is None and drug_name:
            info = self._drug_by_name.get(drug_name.strip().lower())
        info = info or {}

        def _clean(v):
            return None if (v is None or str(v).lower() in {"nan", "none", ""}) else str(v)

        target = _clean(info.get("target"))
        target_pathway = _clean(info.get("target_pathway"))
        if not drug_name:
            drug_name = _clean(info.get("drug_name"))

        summary = None
        if include_summary:
            summary = summarize(
                SummaryInput(
                    cell_line=cell_line,
                    drug_name=drug_name,
                    smiles=smiles,
                    ln_ic50=ln_ic50,
                    ic50_um=ic50_um,
                    sensitivity=sensitivity,
                    threshold=self.threshold,
                    top_genes=[c.as_dict() for c in explanation.top_genes],
                    top_drug_features=[c.as_dict() for c in explanation.top_drug_features],
                    target=target,
                    target_pathway=target_pathway,
                )
            )

        result = {
            "cell_line": cell_line,
            "drug_name": drug_name,
            "smiles": smiles,
            "model": model,
            "target": target,
            "target_pathway": target_pathway,
            "predicted_ln_ic50": ln_ic50,
            "predicted_ic50_um": ic50_um,
            "sensitivity": sensitivity,
            "threshold_ln_ic50": self.threshold,
            "top_genes": [c.as_dict() for c in explanation.top_genes],
            "top_drug_features": [c.as_dict() for c in explanation.top_drug_features],
            "summary": summary,
        }
        self._log(result)
        return result

    def _log(self, result: dict) -> None:
        try:
            from drug_pipeline.db.repository import log_prediction

            log_prediction(
                {
                    "cell_line_name": result["cell_line"],
                    "drug_name": result.get("drug_name"),
                    "drug_smiles": result["smiles"],
                    "model_name": result["model"],
                    "predicted_ln_ic50": result["predicted_ln_ic50"],
                    "predicted_ic50_um": result["predicted_ic50_um"],
                    "sensitivity": result["sensitivity"],
                    "threshold_ln_ic50": result["threshold_ln_ic50"],
                    "top_features": {
                        "genes": result["top_genes"],
                        "drug": result["top_drug_features"],
                    },
                    "summary": result.get("summary"),
                }
            )
        except Exception as exc:  # logging must never break inference
            logger.debug("Prediction logging skipped: %s", exc)


@lru_cache
def get_service() -> InferenceService:
    """Cached service singleton (loaded once per process)."""
    get_settings()  # ensure settings cached
    return InferenceService()
