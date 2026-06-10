"""Artifact path conventions and manifest (de)serialisation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from drug_pipeline.config import get_settings


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path

    @classmethod
    def default(cls) -> "ArtifactPaths":
        return cls(root=get_settings().artifacts_path)

    @property
    def reducer(self) -> Path:
        return self.root / "expression_reducer.joblib"

    @property
    def gbm(self) -> Path:
        return self.root / "gbm.joblib"

    @property
    def mlp(self) -> Path:
        return self.root / "mlp.pt"

    @property
    def expression(self) -> Path:
        return self.root / "expression.parquet"

    @property
    def gene_loadings(self) -> Path:
        return self.root / "gene_loadings.parquet"

    @property
    def drugs(self) -> Path:
        return self.root / "drugs.csv"

    @property
    def cellline_map(self) -> Path:
        return self.root / "cellline_map.csv"

    @property
    def background(self) -> Path:
        return self.root / "shap_background.npy"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"


def save_manifest(paths: ArtifactPaths, manifest: dict) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    with open(paths.manifest, "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)


def load_manifest(paths: ArtifactPaths) -> dict:
    with open(paths.manifest) as fh:
        return json.load(fh)
