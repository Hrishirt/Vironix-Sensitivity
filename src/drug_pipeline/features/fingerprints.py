"""Morgan (ECFP-like) fingerprints from SMILES via RDKit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from drug_pipeline.config import get_settings
from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


def _make_generator(radius: int, n_bits: int):
    """Return a callable mol -> np.ndarray bit vector.

    Prefers the modern ``rdFingerprintGenerator`` API, falling back to the
    legacy ``AllChem`` helper on older RDKit builds.
    """
    from rdkit.Chem import DataStructs

    try:
        from rdkit.Chem import rdFingerprintGenerator as rfg

        gen = rfg.GetMorganGenerator(radius=radius, fpSize=n_bits)

        def _fp(mol) -> np.ndarray:
            bv = gen.GetFingerprint(mol)
            arr = np.zeros((n_bits,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            return arr

        return _fp
    except Exception:  # pragma: no cover - exercised only on old RDKit
        from rdkit.Chem import AllChem

        def _fp(mol) -> np.ndarray:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            arr = np.zeros((n_bits,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            return arr

        return _fp


def smiles_to_fingerprint(
    smiles: str, radius: int | None = None, n_bits: int | None = None
) -> np.ndarray | None:
    """Single SMILES -> bit vector (or ``None`` if SMILES is invalid)."""
    from rdkit import Chem

    settings = get_settings()
    radius = radius if radius is not None else settings.morgan_radius
    n_bits = n_bits if n_bits is not None else settings.morgan_nbits

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    fp = _make_generator(radius, n_bits)
    return fp(mol)


def compute_fingerprints(drugs: pd.DataFrame) -> pd.DataFrame:
    """Compute Morgan fingerprints for a drug table.

    Parameters
    ----------
    drugs : dataframe with ``drug_id`` and ``smiles`` columns.

    Returns
    -------
    dataframe indexed by ``drug_id`` with ``fp__0..fp__{n-1}`` columns; drugs
    with invalid/missing SMILES are dropped.
    """
    settings = get_settings()
    radius, n_bits = settings.morgan_radius, settings.morgan_nbits
    from rdkit import Chem

    fp_fn = _make_generator(radius, n_bits)
    rows: dict[int, np.ndarray] = {}
    n_bad = 0
    for _, row in drugs.iterrows():
        smiles = row.get(S.SMILES)
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        if mol is None:
            n_bad += 1
            continue
        rows[int(row[S.DRUG_ID])] = fp_fn(mol)

    if not rows:
        raise ValueError("No valid SMILES could be parsed into fingerprints.")

    cols = [f"{S.FP_PREFIX}{i}" for i in range(n_bits)]
    out = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    out.index.name = S.DRUG_ID
    logger.info(
        "Computed %d-bit Morgan fingerprints for %d drugs (%d skipped)",
        n_bits,
        len(out),
        n_bad,
    )
    return out
