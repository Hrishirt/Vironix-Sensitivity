"""Database engine/session management.

The database is treated as an optional dependency: if Postgres is unreachable,
the API still serves predictions and simply skips audit logging.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from drug_pipeline.config import get_settings
from drug_pipeline.db.models import Base
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)

_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        url = get_settings().sqlalchemy_url
        _engine = create_engine(url, pool_pre_ping=True, future=True)
    return _engine


def get_session_factory() -> sessionmaker:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), class_=Session, expire_on_commit=False)
    return _SessionLocal


def init_db() -> bool:
    """Create tables if they do not exist. Returns True on success."""
    try:
        Base.metadata.create_all(get_engine())
        logger.info("Database initialised.")
        return True
    except SQLAlchemyError as exc:
        logger.warning("Could not initialise database: %s", exc)
        return False


@contextmanager
def session_scope() -> Iterator[Session | None]:
    """Transactional scope; yields ``None`` if the DB is unavailable."""
    factory = get_session_factory()
    try:
        session = factory()
    except SQLAlchemyError as exc:
        logger.warning("DB session unavailable: %s", exc)
        yield None
        return

    try:
        yield session
        session.commit()
    except SQLAlchemyError as exc:
        session.rollback()
        logger.warning("DB transaction rolled back: %s", exc)
    finally:
        session.close()
