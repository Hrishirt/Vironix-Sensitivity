"""Biological sanity check: do SHAP gene drivers recover known drug targets?

For each drug with an annotated protein target (from the GDSC ``TARGET`` column),
we aggregate SHAP gene attributions across a sample of cell lines and ask whether
the drug's known target gene ranks among the most influential genes. A model that
has learned real pharmacology should, on average, rank target genes well above
chance.

This is an *exploratory* validation: the PCA->gene back-projection is approximate
and many GDSC targets are pathways rather than single genes, so it is reported as
enrichment, not proof.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from drug_pipeline.config import get_settings
from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


@dataclass
class TargetRecovery:
    drug_name: str
    target_gene: str
    rank: int
    n_genes: int
    percentile: float  # 0 = top gene, 1 = bottom


def _parse_targets(raw: object) -> list[str]:
    """Split a GDSC TARGET cell into individual gene-symbol-like tokens."""
    if not isinstance(raw, str):
        return []
    tokens = re.split(r"[,;/]| and ", raw)
    out = []
    for t in tokens:
        t = t.strip().upper()
        # Keep things that look like gene symbols (letters+digits, no spaces).
        if re.fullmatch(r"[A-Z0-9\-]{2,15}", t) and not t.startswith("("):
            out.append(t)
    return out


def run_known_association_check(
    n_cell_lines: int = 40,
    n_drugs: int | None = None,
    seed: int | None = None,
) -> dict:
    """Aggregate SHAP gene attributions per drug and score target recovery.

    Returns a JSON-serialisable summary and writes it to
    ``artifacts/known_associations.json``.
    """
    from drug_pipeline.api.service import InferenceService
    from drug_pipeline.explain.shap_explain import ShapExplainer

    settings = get_settings()
    seed = seed if seed is not None else settings.random_seed
    rng = np.random.default_rng(seed)

    svc = InferenceService()
    drugs = svc.drugs.copy()
    if S.TARGET not in drugs.columns:
        logger.warning("No target column in drugs table; skipping recovery check.")
        return {"available": False}

    # Genes the model actually knows about (after expression QC).
    gene_universe = {c.replace(S.GENE_PREFIX, "") for c in svc.gene_loadings.columns}

    # Build a fresh explainer that returns many gene attributions.
    explainer = ShapExplainer(
        model=svc.gbm,
        background=np.load(svc.paths.background),
        feature_names=svc.feature_names,
        pca_columns=svc.pca_columns,
        fp_columns=svc.fp_columns,
        gene_loadings=svc.gene_loadings,
    )

    cosmic_ids = list(svc.expression.index)
    sample_cells = rng.choice(
        len(cosmic_ids), size=min(n_cell_lines, len(cosmic_ids)), replace=False
    )
    sample_cosmic = [cosmic_ids[i] for i in sample_cells]
    pca_cache = {
        c: svc.reducer.transform(svc.expression.loc[[c]]).to_numpy().reshape(-1)
        for c in sample_cosmic
    }

    drug_rows = drugs[drugs[S.SMILES].notna()]
    if n_drugs is not None:
        drug_rows = drug_rows.head(n_drugs)

    recoveries: list[TargetRecovery] = []
    n_total_genes = len(svc.gene_loadings.columns)

    from drug_pipeline.features.fingerprints import smiles_to_fingerprint

    for _, drug in drug_rows.iterrows():
        targets = [t for t in _parse_targets(drug.get(S.TARGET)) if t in gene_universe]
        if not targets:
            continue
        fp = smiles_to_fingerprint(drug[S.SMILES])
        if fp is None:
            continue
        fp = fp.astype(np.float32)

        # Mean |SHAP|-projected-to-genes across sampled cell lines.
        gene_names = [c.replace(S.GENE_PREFIX, "") for c in svc.gene_loadings.columns]
        loadings = svc.gene_loadings.values  # (n_pca, n_genes)
        agg = np.zeros(n_total_genes, dtype=float)
        for c in sample_cosmic:
            x = np.concatenate([pca_cache[c], fp]).reshape(1, -1).astype(np.float32)
            sv, _ = explainer._shap_values(x)
            pca_sv = sv[: explainer.n_pca]
            agg += np.abs(pca_sv @ loadings)
        order = np.argsort(-agg)
        rank_of = {gene_names[idx]: r for r, idx in enumerate(order)}

        for tgt in targets:
            r = rank_of.get(tgt)
            if r is not None:
                recoveries.append(
                    TargetRecovery(
                        drug_name=str(drug[S.DRUG_NAME]),
                        target_gene=tgt,
                        rank=int(r),
                        n_genes=n_total_genes,
                        percentile=float(r / n_total_genes),
                    )
                )

    if not recoveries:
        logger.warning("No drug targets fell within the gene universe.")
        return {"available": False}

    percentiles = np.array([rec.percentile for rec in recoveries])
    summary = {
        "available": True,
        "n_drug_targets_scored": len(recoveries),
        "median_target_percentile": float(np.median(percentiles)),
        "frac_target_in_top_5pct": float((percentiles <= 0.05).mean()),
        "frac_target_in_top_10pct": float((percentiles <= 0.10).mean()),
        "expected_by_chance_top_10pct": 0.10,
        "examples": [
            {
                "drug": rec.drug_name,
                "target_gene": rec.target_gene,
                "rank": rec.rank,
                "of_genes": rec.n_genes,
                "percentile": round(rec.percentile, 4),
            }
            for rec in sorted(recoveries, key=lambda x: x.percentile)[:15]
        ],
    }

    out_path = settings.artifacts_path / "known_associations.json"
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info(
        "Target recovery: median percentile %.3f; %.0f%% of targets in top 10%% "
        "(chance=10%%)",
        summary["median_target_percentile"],
        100 * summary["frac_target_in_top_10pct"],
    )
    return summary
