"""Canonical column names used across the pipeline.

GDSC raw files use a variety of column headers across releases. We normalise
everything to these stable internal names so downstream code never depends on a
particular release's spelling.
"""
from __future__ import annotations

# Drug-response table (one row per cell-line x drug screen)
COSMIC_ID = "cosmic_id"
CELL_LINE = "cell_line_name"
DRUG_ID = "drug_id"
DRUG_NAME = "drug_name"
LN_IC50 = "ln_ic50"
AUC = "auc"

# Drug table
SMILES = "smiles"
PUBCHEM_ID = "pubchem_id"
SYNONYMS = "synonyms"
TARGET = "target"
TARGET_PATHWAY = "target_pathway"

# Expression: a wide matrix indexed by cell line with one column per gene symbol.
GENE_PREFIX = "gene__"
FP_PREFIX = "fp__"
PCA_PREFIX = "pc__"
