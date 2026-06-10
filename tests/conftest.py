"""Shared pytest fixtures and environment setup."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure the src/ layout is importable without installation.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session", autouse=True)
def _test_env(tmp_path_factory):
    """Point the app at synthetic data and a throwaway artifacts/data dir."""
    base = tmp_path_factory.mktemp("dp")
    os.environ["USE_SYNTHETIC_DATA"] = "true"
    os.environ["DATA_DIR"] = str(base / "data")
    os.environ["ARTIFACTS_DIR"] = str(base / "artifacts")
    os.environ["OPENAI_API_KEY"] = ""  # force deterministic template summary
    os.environ["DATABASE_URL"] = "postgresql+psycopg2://x:x@127.0.0.1:1/none"  # unreachable

    from drug_pipeline.config import get_settings

    get_settings.cache_clear()
    get_settings().ensure_dirs()
    yield base
