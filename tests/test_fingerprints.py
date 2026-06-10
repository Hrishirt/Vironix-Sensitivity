"""Tests for Morgan fingerprint generation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from drug_pipeline.data import schema as S
from drug_pipeline.features.fingerprints import compute_fingerprints, smiles_to_fingerprint


def test_valid_smiles_produces_bit_vector():
    fp = smiles_to_fingerprint("CCO", radius=2, n_bits=2048)
    assert fp is not None
    assert fp.shape == (2048,)
    assert set(np.unique(fp)).issubset({0, 1})
    assert fp.sum() > 0


def test_invalid_smiles_returns_none():
    assert smiles_to_fingerprint("not_a_molecule", radius=2, n_bits=2048) is None


def test_compute_fingerprints_drops_invalid():
    drugs = pd.DataFrame(
        {
            S.DRUG_ID: pd.array([1, 2, 3], dtype="Int64"),
            S.SMILES: ["CCO", "invalid$$$", "c1ccccc1"],
        }
    )
    fp = compute_fingerprints(drugs)
    assert fp.shape[1] == 2048
    assert set(fp.index) == {1, 3}
