"""Central configuration loaded from environment / .env.

All tunable knobs live here so that scripts, the training pipeline and the API
share a single, validated source of truth.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root = three levels up from this file (src/drug_pipeline/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings, populated from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- Database ----
    postgres_user: str = "drug"
    postgres_password: str = "drugpass"
    postgres_db: str = "drugdb"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: Optional[str] = None

    # ---- Paths ----
    data_dir: str = "data"
    artifacts_dir: str = "artifacts"

    # ---- Modeling ----
    pca_components: int = 256
    morgan_radius: int = 2
    morgan_nbits: int = 2048
    sensitivity_lnic50_threshold: Optional[float] = None
    random_seed: int = 42

    # ---- LLM ----
    openai_api_key: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2

    # ---- Misc ----
    log_level: str = "INFO"
    use_synthetic_data: bool = False

    # ---------- Derived ----------
    @computed_field  # type: ignore[misc]
    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def data_path(self) -> Path:
        p = (REPO_ROOT / self.data_dir) if not Path(self.data_dir).is_absolute() else Path(self.data_dir)
        return p

    @property
    def raw_dir(self) -> Path:
        return self.data_path / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_path / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_path / "processed"

    @property
    def artifacts_path(self) -> Path:
        p = (
            (REPO_ROOT / self.artifacts_dir)
            if not Path(self.artifacts_dir).is_absolute()
            else Path(self.artifacts_dir)
        )
        return p

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.interim_dir, self.processed_dir, self.artifacts_path):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
