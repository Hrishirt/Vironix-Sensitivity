"""Resolve drug SMILES strings from PubChem.

The GDSC 8.x screened-compounds list has no PubChem/SMILES column, so SMILES are
resolved from the drug **name** (with synonym fallback) via the PubChem PUG-REST
API. If a PubChem CID is available it is tried first. Results are cached to
``data/interim/drug_smiles.csv`` so the network is only hit once.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from drug_pipeline.config import get_settings
from drug_pipeline.data import schema as S
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)

PUBCHEM_CID_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/"
    "CanonicalSMILES/TXT"
)
PUBCHEM_NAME_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/"
    "CanonicalSMILES/TXT"
)


def _first_cid(raw_value: object) -> str | None:
    """Extract the first usable integer CID from a messy PubChem cell."""
    if raw_value is None:
        return None
    text = str(raw_value).strip().lower()
    if text in {"", "none", "nan", "several", "-"}:
        return None
    match = re.search(r"\d+", text)
    return match.group(0) if match else None


def _clean_name(name: object) -> str | None:
    """Normalise a drug name for a PubChem name lookup."""
    if name is None:
        return None
    text = str(name).strip()
    if not text or text.lower() in {"nan", "none", "-"}:
        return None
    # Drop trailing parenthetical qualifiers, e.g. "Nutlin-3a (-)" -> "Nutlin-3a".
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    return text or None


def _candidate_names(row: pd.Series) -> list[str]:
    """Ordered, de-duplicated name candidates: drug name then synonyms."""
    names: list[str] = []
    primary = _clean_name(row.get(S.DRUG_NAME))
    if primary:
        names.append(primary)
    syn_raw = row.get(S.SYNONYMS)
    if isinstance(syn_raw, str):
        for token in syn_raw.split(","):
            cleaned = _clean_name(token)
            if cleaned and cleaned.lower() not in {n.lower() for n in names}:
                names.append(cleaned)
    return names


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _fetch(url: str) -> str | None:
    resp = requests.get(url, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    body = resp.text.strip()
    if not body:
        return None
    return body.splitlines()[0].strip() or None


def _resolve_one(row: pd.Series, sleep: float) -> str | None:
    """Resolve a single drug's SMILES via CID, then name, then synonyms."""
    cid = _first_cid(row.get(S.PUBCHEM_ID))
    if cid is not None:
        try:
            smiles = _fetch(PUBCHEM_CID_URL.format(cid=cid))
            if smiles:
                return smiles
        except Exception as exc:
            logger.debug("CID %s lookup failed: %s", cid, exc)
        finally:
            time.sleep(sleep)

    for name in _candidate_names(row):
        try:
            smiles = _fetch(PUBCHEM_NAME_URL.format(name=requests.utils.quote(name)))
            if smiles:
                return smiles
        except Exception as exc:
            logger.debug("Name '%s' lookup failed: %s", name, exc)
        finally:
            time.sleep(sleep)
    return None


def resolve_smiles(
    compounds_df: pd.DataFrame,
    cache_path: Path | None = None,
    sleep: float = 0.15,
) -> pd.DataFrame:
    """Return ``[drug_id, drug_name, target, target_pathway, pubchem_id, smiles]``.

    Uses an on-disk cache so repeated runs do not re-hit PubChem.
    """
    settings = get_settings()
    cache_path = cache_path or (settings.interim_dir / "drug_smiles.csv")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[str, str] = {}
    if cache_path.exists():
        prev = pd.read_csv(cache_path)
        cached = {
            str(r[S.DRUG_ID]): r[S.SMILES]
            for _, r in prev.iterrows()
            if isinstance(r.get(S.SMILES), str) and r[S.SMILES]
        }
        logger.info("Loaded %d cached SMILES from %s", len(cached), cache_path.name)

    records: list[dict] = []
    n_lookup = 0
    for _, row in compounds_df.iterrows():
        drug_id = str(row[S.DRUG_ID])
        smiles = cached.get(drug_id)
        if smiles is None:
            smiles = _resolve_one(row, sleep)
            n_lookup += 1
            if n_lookup % 25 == 0:
                logger.info("  ...resolved %d new drugs so far", n_lookup)
        records.append(
            {
                S.DRUG_ID: row[S.DRUG_ID],
                S.DRUG_NAME: row.get(S.DRUG_NAME),
                S.TARGET: row.get(S.TARGET),
                S.TARGET_PATHWAY: row.get(S.TARGET_PATHWAY),
                S.PUBCHEM_ID: row.get(S.PUBCHEM_ID),
                S.SMILES: smiles,
            }
        )

    out = pd.DataFrame.from_records(records)
    out.to_csv(cache_path, index=False)
    n_ok = out[S.SMILES].notna().sum()
    logger.info("Resolved SMILES for %d / %d drugs", n_ok, len(out))
    return out
