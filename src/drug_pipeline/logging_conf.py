"""Project-wide logging configuration."""
from __future__ import annotations

import logging
import sys

from drug_pipeline.config import get_settings

_CONFIGURED = False


def setup_logging(level: str | None = None) -> None:
    """Configure root logging once with a concise, readable format."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_level = (level or get_settings().log_level).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Tame noisy third-party loggers.
    for noisy in ("httpx", "urllib3", "openai", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
