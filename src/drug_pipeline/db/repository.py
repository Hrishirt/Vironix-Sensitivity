"""High-level persistence helpers (DB-optional, never raises to caller)."""
from __future__ import annotations

import pandas as pd

from drug_pipeline.data import schema as S
from drug_pipeline.db.models import CellLine, Drug, Prediction
from drug_pipeline.db.session import session_scope
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


def upsert_reference_data(cell_lines: pd.DataFrame, drugs: pd.DataFrame) -> None:
    """Populate ``cell_lines`` and ``drugs`` reference tables (best effort)."""
    with session_scope() as session:
        if session is None:
            return
        for _, r in cell_lines.iterrows():
            session.merge(CellLine(cosmic_id=int(r[S.COSMIC_ID]), name=str(r[S.CELL_LINE])))
        for _, r in drugs.iterrows():
            session.merge(
                Drug(
                    drug_id=int(r[S.DRUG_ID]),
                    name=str(r.get(S.DRUG_NAME)),
                    smiles=(str(r[S.SMILES]) if pd.notna(r.get(S.SMILES)) else None),
                    pubchem_id=(str(r[S.PUBCHEM_ID]) if pd.notna(r.get(S.PUBCHEM_ID)) else None),
                )
            )
    logger.info("Upserted %d cell lines and %d drugs.", len(cell_lines), len(drugs))


def log_prediction(record: dict) -> None:
    """Persist a single prediction audit record (best effort)."""
    with session_scope() as session:
        if session is None:
            return
        session.add(Prediction(**record))
