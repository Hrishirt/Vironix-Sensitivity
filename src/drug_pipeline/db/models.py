"""SQLAlchemy ORM models."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    pass


class CellLine(Base):
    __tablename__ = "cell_lines"

    cosmic_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), index=True)
    tissue: Mapped[str | None] = mapped_column(String(128), nullable=True)


class Drug(Base):
    __tablename__ = "drugs"

    drug_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(256), index=True)
    smiles: Mapped[str | None] = mapped_column(Text, nullable=True)
    pubchem_id: Mapped[str | None] = mapped_column(String(64), nullable=True)


class Prediction(Base):
    """Audit log of every inference request and its result."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    cell_line_name: Mapped[str] = mapped_column(String(128), index=True)
    drug_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    drug_smiles: Mapped[str] = mapped_column(Text)
    model_name: Mapped[str] = mapped_column(String(32))

    predicted_ln_ic50: Mapped[float] = mapped_column(Float)
    predicted_ic50_um: Mapped[float] = mapped_column(Float)
    sensitivity: Mapped[str] = mapped_column(String(16))
    threshold_ln_ic50: Mapped[float] = mapped_column(Float)

    top_features: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
