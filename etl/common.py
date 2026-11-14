"""Shared helpers for the ETL pipeline: settings, environment and DuckDB connection."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import duckdb
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for command-line runs."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def load_env() -> None:
    """Load variables from the project .env file, if present."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        logger.debug("No .env file found at %s", env_path)


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """Load config/settings.yaml. YAML dates are parsed into datetime.date objects."""
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Resolve a path from settings relative to the project root."""
    return PROJECT_ROOT / relative


def get_connection(db_path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection with httpfs loaded and the Hugging Face secret registered.

    Args:
        db_path: DuckDB database file; None opens an in-memory database.
    """
    load_env()
    con = duckdb.connect(str(db_path) if db_path else ":memory:")
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")

    token = os.getenv("HF_TOKEN")
    if token:
        # Secret DDL does not accept bound parameters, so escape the literal instead.
        escaped = token.replace("'", "''")
        con.execute(f"CREATE OR REPLACE SECRET hf (TYPE HUGGINGFACE, TOKEN '{escaped}')")
        logger.info("Registered Hugging Face secret from HF_TOKEN")
    else:
        logger.warning("HF_TOKEN is not set; reading the dataset anonymously (may be rate-limited)")
    return con
