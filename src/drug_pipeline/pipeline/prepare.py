"""Prepare the three core tables (response, drugs+SMILES, expression).

Either loads real GDSC data from ``data/raw`` (downloading if necessary) or
generates synthetic data, depending on ``USE_SYNTHETIC_DATA``.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from drug_pipeline.config import get_settings
from drug_pipeline.data import loaders, schema as S, synthetic
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


@dataclass
class PreparedData:
    response: pd.DataFrame  # [cosmic_id, cell_line_name, drug_id, drug_name, ln_ic50, auc]
    drugs: pd.DataFrame     # [drug_id, drug_name, pubchem_id, smiles]
    expression: pd.DataFrame  # index=cosmic_id, columns=gene__*


def prepare_real() -> PreparedData:
    """Load (downloading if needed) and normalise the real GDSC datasets."""
    from drug_pipeline.data import download
    from drug_pipeline.data.smiles import resolve_smiles

    files = download.download_all()
    response = loaders.load_drug_response(files.response)
    compounds = loaders.load_compounds(files.compounds)
    expression = loaders.load_expression(files.expression)

    # Only resolve SMILES for compounds actually screened in the response set.
    screened_ids = set(response[S.DRUG_ID].dropna().astype(int))
    compounds = compounds[compounds[S.DRUG_ID].astype(int).isin(screened_ids)]
    logger.info("Resolving SMILES for %d screened compounds...", len(compounds))

    drugs = resolve_smiles(compounds)
    drugs = drugs[drugs[S.SMILES].notna()].reset_index(drop=True)

    # Keep only response rows whose drug has a resolved SMILES and whose cell
    # line has an expression profile (avoids empty feature joins downstream).
    response = response[response[S.DRUG_ID].isin(drugs[S.DRUG_ID])]
    response = response[response[S.COSMIC_ID].astype("Int64").isin(expression.index)]
    response = response.reset_index(drop=True)
    logger.info(
        "Real data ready: %d responses, %d drugs, %d cell lines with expression",
        len(response),
        len(drugs),
        response[S.COSMIC_ID].nunique(),
    )
    return PreparedData(response=response, drugs=drugs, expression=expression)


def prepare_synthetic() -> PreparedData:
    settings = get_settings()
    data = synthetic.generate(seed=settings.random_seed)
    logger.info(
        "Synthetic data: %d responses, %d drugs, expression %s",
        len(data["response"]),
        len(data["drugs"]),
        tuple(data["expression"].shape),
    )
    return PreparedData(
        response=data["response"], drugs=data["drugs"], expression=data["expression"]
    )


def prepare() -> PreparedData:
    settings = get_settings()
    if settings.use_synthetic_data:
        logger.info("USE_SYNTHETIC_DATA=true -> generating synthetic dataset.")
        return prepare_synthetic()
    try:
        return prepare_real()
    except Exception as exc:
        logger.error("Real data preparation failed (%s).", exc)
        raise
