"""Shared helpers for AI services: settings and the Azure OpenAI client."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from openai import AzureOpenAI

from etl.common import load_env, load_settings, project_path, setup_logging

__all__ = ["get_openai_client", "load_settings", "project_path", "setup_logging", "write_parquet"]


def get_openai_client(settings: dict[str, Any], max_retries: int = 8) -> AzureOpenAI:
    """Return an Azure OpenAI client from .env and the `ai` settings.

    The client retries rate-limited (HTTP 429) and transient errors with backoff.
    """
    load_env()
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    key = os.getenv("AZURE_OPENAI_KEY")
    if not endpoint or not key:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY must be set in .env")
    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=key,
        api_version=settings["ai"]["API_VERSION"],
        max_retries=max_retries,
    )


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a Parquet file atomically: a crash never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
