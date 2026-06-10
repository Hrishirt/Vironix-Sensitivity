"""Load raw GDSC files into normalised pandas dataframes.

These functions hide the column-name churn across GDSC releases: callers always
receive the canonical column names defined in ``schema.py``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


def _pick(columns: list[str], *candidates: str) -> str:
    """Case-insensitive lookup of the first matching column name."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    raise KeyError(f"None of {candidates} found in columns {columns[:20]}...")


def load_drug_response(path: Path) -> pd.DataFrame:
    """Load GDSC2 fitted dose-response -> [cosmic_id, cell_line_name, drug_id,
    drug_name, ln_ic50, auc]."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    cols = list(df.columns)

    out = pd.DataFrame(
        {
            S.COSMIC_ID: df[_pick(cols, "COSMIC_ID")].astype("Int64"),
            S.CELL_LINE: df[_pick(cols, "CELL_LINE_NAME")].astype(str),
            S.DRUG_ID: df[_pick(cols, "DRUG_ID")].astype("Int64"),
            S.DRUG_NAME: df[_pick(cols, "DRUG_NAME")].astype(str),
            S.LN_IC50: df[_pick(cols, "LN_IC50")].astype(float),
            S.AUC: df[_pick(cols, "AUC")].astype(float),
        }
    )
    out = out.dropna(subset=[S.COSMIC_ID, S.DRUG_ID, S.LN_IC50])
    logger.info("Loaded %d drug-response rows", len(out))
    return out


def _optional(df: pd.DataFrame, *candidates: str) -> pd.Series:
    """Return the first matching column as str, or empty strings if absent."""
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return df[lower[cand.lower()]].astype(str)
    return pd.Series([""] * len(df), index=df.index)


def load_compounds(path: Path) -> pd.DataFrame:
    """Load screened-compounds list.

    Returns ``[drug_id, drug_name, synonyms, target, target_pathway, pubchem_id]``.
    The GDSC 8.x compounds file has no PubChem column, so ``pubchem_id`` may be
    empty; SMILES are then resolved by name/synonym (see ``smiles.py``).
    """
    df = pd.read_csv(path)
    cols = list(df.columns)
    out = pd.DataFrame(
        {
            S.DRUG_ID: df[_pick(cols, "DRUG_ID")].astype("Int64"),
            S.DRUG_NAME: df[_pick(cols, "DRUG_NAME")].astype(str),
            S.SYNONYMS: _optional(df, "SYNONYMS"),
            S.TARGET: _optional(df, "TARGET"),
            S.TARGET_PATHWAY: _optional(df, "TARGET_PATHWAY"),
            S.PUBCHEM_ID: _optional(df, "PubCHEM", "PUBCHEM"),
        }
    )
    out = out.drop_duplicates(subset=[S.DRUG_ID])
    logger.info("Loaded %d compounds", len(out))
    return out


def load_expression(path: Path) -> pd.DataFrame:
    """Load RMA-normalised expression.

    Raw layout: genes as rows, cell lines as columns named ``DATA.<cosmic_id>``.
    Returns a cell-line-indexed wide matrix: index = cosmic_id (int),
    columns = ``gene__<SYMBOL>``.
    """
    raw = pd.read_csv(path, sep="\t", low_memory=False)
    gene_col = raw.columns[0]  # GENE_SYMBOLS
    # Drop the human-readable title column if present.
    data_cols = [c for c in raw.columns[1:] if str(c).upper().startswith("DATA.")]
    if not data_cols:
        # Fallback: assume every column after the first two is a sample.
        data_cols = list(raw.columns[2:])

    genes = raw[gene_col].astype(str).values
    expr = raw[data_cols].apply(pd.to_numeric, errors="coerce")
    expr.index = genes
    # Drop genes without a symbol or all-NaN rows.
    expr = expr[~expr.index.isin(["nan", "", "None"])]
    expr = expr.dropna(how="all")

    # Transpose: rows = cell lines, columns = genes.
    mat = expr.T
    # Column headers look like ``DATA.<cosmic_id>``. pandas appends ``.1`` etc.
    # to duplicate headers, so take the integer cosmic id before any suffix.
    cosmic = [int(str(c).replace("DATA.", "").split(".")[0]) for c in mat.index]
    mat.index = cosmic
    mat.index.name = S.COSMIC_ID
    mat.columns = [f"{S.GENE_PREFIX}{g}" for g in mat.columns]

    # Collapse duplicate gene symbols (columns) by mean.
    mat = mat.T.groupby(level=0).mean().T
    # Collapse duplicate cell lines (rows, from duplicate DATA columns) by mean.
    mat = mat.groupby(level=0).mean()
    mat = mat.fillna(mat.mean(numeric_only=True))
    logger.info("Loaded expression: %d cell lines x %d genes", mat.shape[0], mat.shape[1])
    return mat
