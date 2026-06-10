"""Download raw GDSC datasets.

Sources (https://www.cancerrxgene.org/downloads/bulk_download):
  * GDSC2 fitted dose-response parameters (contains ln IC50 per cell-line x drug)
  * GDSC gene expression, RMA-normalised basal expression (~17k genes)
  * Screened-compounds list (drug id -> drug name -> PubChem id)

GDSC does not ship SMILES directly; SMILES are resolved from PubChem ids in
``smiles.py``.

If real downloads are unavailable (offline / firewalled environment), set
``USE_SYNTHETIC_DATA=true`` and use ``synthetic.py`` instead.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from drug_pipeline.config import get_settings
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)

# Public mirrors hosted by the Sanger Institute / cancerrxgene.
GDSC2_RESPONSE_URL = (
    "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/"
    "GDSC2_fitted_dose_response_27Oct23.xlsx"
)
SCREENED_COMPOUNDS_URL = (
    "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/"
    "screened_compounds_rel_8.5.csv"
)
EXPRESSION_URL = (
    "https://www.cancerrxgene.org/gdsc1000/GDSC1000_WebResources/Data/"
    "preprocessed/Cell_line_RMA_proc_basalExp.txt.zip"
)


@dataclass(frozen=True)
class RawFiles:
    """Resolved paths to the raw input files."""

    response: Path
    compounds: Path
    expression: Path


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
def _download(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    """Stream ``url`` to ``dest`` with a progress bar. Idempotent."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Already present: %s", dest.name)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest.name)

    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tmp, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
        ) as bar:
            for block in resp.iter_content(chunk_size=chunk):
                fh.write(block)
                bar.update(len(block))

    tmp.replace(dest)
    return dest


def _unzip_single(zip_path: Path, dest: Path) -> Path:
    """Extract the first member of a single-file zip to ``dest``."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with zipfile.ZipFile(zip_path) as zf:
        member = zf.namelist()[0]
        logger.info("Extracting %s -> %s", member, dest.name)
        with zf.open(member) as src, open(dest, "wb") as out:
            out.write(src.read())
    return dest


def download_all(force: bool = False) -> RawFiles:
    """Download and stage all raw GDSC files; returns their resolved paths."""
    settings = get_settings()
    settings.ensure_dirs()
    raw = settings.raw_dir

    response = raw / "GDSC2_fitted_dose_response.xlsx"
    compounds = raw / "screened_compounds.csv"
    expression_zip = raw / "Cell_line_RMA_proc_basalExp.txt.zip"
    expression = raw / "Cell_line_RMA_proc_basalExp.txt"

    if force:
        for p in (response, compounds, expression_zip, expression):
            p.unlink(missing_ok=True)

    _download(GDSC2_RESPONSE_URL, response)
    _download(SCREENED_COMPOUNDS_URL, compounds)

    # Expression: the GDSC1000 RMA file's public URL has been retired upstream.
    # If the file (or its zip) has already been staged into data/raw, use it;
    # otherwise attempt the (possibly dead) download and surface a clear error.
    if not (expression.exists() and expression.stat().st_size > 0):
        if expression_zip.exists() and expression_zip.stat().st_size > 0:
            _unzip_single(expression_zip, expression)
        else:
            try:
                _download(EXPRESSION_URL, expression_zip)
                _unzip_single(expression_zip, expression)
            except Exception as exc:
                raise FileNotFoundError(
                    "Gene expression matrix not found and its upstream URL is no "
                    f"longer available ({exc}). Please place "
                    "'Cell_line_RMA_proc_basalExp.txt' into data/raw/ manually. "
                    "Source: Cell Model Passports / ArrayExpress E-MTAB-3610."
                ) from exc

    return RawFiles(response=response, compounds=compounds, expression=expression)


if __name__ == "__main__":  # pragma: no cover
    files = download_all()
    logger.info("Done: %s", files)
