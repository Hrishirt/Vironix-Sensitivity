"""Pydantic request/response models for the API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    cell_line: str = Field(..., description="GDSC cell-line name, e.g. 'MCF7'.")
    smiles: str = Field(..., description="Drug SMILES string.")
    model: Literal["gbm", "mlp"] = Field("gbm", description="Which trained model to use.")
    drug_name: Optional[str] = Field(None, description="Optional human-readable drug name.")
    include_summary: bool = Field(True, description="Generate the LLM plain-English summary.")
    top_k: int = Field(10, ge=1, le=50, description="Number of top SHAP features to return.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "cell_line": "MCF7",
                "smiles": "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
                "model": "gbm",
                "drug_name": "Erlotinib",
            }
        }
    }


class FeatureItem(BaseModel):
    name: str
    value: Optional[float] = None
    shap: float


class PredictResponse(BaseModel):
    cell_line: str
    drug_name: Optional[str]
    smiles: str
    model: str
    target: Optional[str] = None
    target_pathway: Optional[str] = None

    predicted_ln_ic50: float
    predicted_ic50_um: float
    sensitivity: Literal["sensitive", "resistant"]
    threshold_ln_ic50: float

    top_genes: list[FeatureItem]
    top_drug_features: list[FeatureItem]
    summary: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    data_mode: str = "unknown"  # "real" | "synthetic"
    n_cell_lines: int
    n_drugs: int
    n_features: int
    database: str
