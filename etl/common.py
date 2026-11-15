"""Shared helpers for the ETL pipeline: settings, environment and DuckDB connection."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"

logger = logging.getLogger(__name__)

# DuckDB includes the HTTP response headers in the error message of a failed request.
RETRY_AFTER_RE = re.compile(r'"header_Retry-After":"(\d+)"')
MAX_RATE_LIMIT_RETRIES = 5
DEFAULT_RETRY_WAIT_SECONDS = 120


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


def date_glob(dataset_path: str, snapshot: date) -> str:
    """Restrict the dataset glob to one snapshot date."""
    return dataset_path.replace("date=*", f"date={snapshot.isoformat()}")


def query_with_retry(
    con: duckdb.DuckDBPyConnection, query: str, params: list[str]
) -> pd.DataFrame:
    """Run a query, waiting and retrying when Hugging Face rate-limits us (HTTP 429)."""
    for attempt in range(1, MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return con.execute(query, params).df()
        except duckdb.Error as exc:
            message = str(exc)
            if "429" not in message or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            match = RETRY_AFTER_RE.search(message)
            wait = int(match.group(1)) + 5 if match else DEFAULT_RETRY_WAIT_SECONDS
            logger.warning(
                "Rate limited by Hugging Face (attempt %d/%d); waiting %ds",
                attempt, MAX_RATE_LIMIT_RETRIES, wait,
            )
            time.sleep(wait)
    raise AssertionError("unreachable")
