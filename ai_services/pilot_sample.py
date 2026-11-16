"""Pilot only: build a small sample in the shape of the S3 exchange files.

S3 (cleaning) does not exist yet, so this script stands in for it on a one-day staging file
(`data/pilot/staging_<date>.duckdb`, built with S1 + S2 for that date). It strips HTML with a
simple rule and writes, under `data/pilot/` (never `data/exchange/`):

- `cleaned_postings.parquet`: `job_id`, `title`, `description_text` (empty string when there
  is no description), `company_name`, `department`; all postings, as agreed for S3
  (`docs/data_contract.md`). `company_name` is a stand-in (source slug; Workday tenant) until S3 sets real names.
- `jobs_sample.parquet`: the same sample plus postings without a description, with the job
  fields the search pilot loads into Cosmos DB (`description_text` is NULL when missing).

Throwaway: replaced by the real S3 output once it exists.

Usage: python -m ai_services.pilot_sample [--db PATH] [--with-description N] [--without-description N]
"""

from __future__ import annotations

import argparse
import html
import logging
import re
import warnings

import duckdb
import pandas as pd
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

from ai_services.common import load_settings, project_path, setup_logging, write_parquet

logger = logging.getLogger(__name__)

PILOT_DIR = "data/pilot"
DEFAULT_DB = f"{PILOT_DIR}/staging_2026-10-31.duckdb"
# Text shorter than this after stripping HTML counts as no description (e.g. "<p></p>").
MIN_DESCRIPTION_CHARS = 50
# Sources whose postings are often missing a description (docs/design.md section 1).
NO_DESCRIPTION_SOURCES = ["workday", "smartrecruiters"]

WHITESPACE_RE = re.compile(r"\s+")
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)


def html_to_text(raw: str | None) -> str | None:
    """Convert description HTML to plain text; None when nothing meaningful is left.

    Greenhouse stores entity-escaped HTML (`&lt;p&gt;`), so it is unescaped first.
    """
    if not isinstance(raw, str):  # NULL arrives as None or NaN
        return None
    if "&lt;" in raw[:500]:
        raw = html.unescape(raw)
    text = BeautifulSoup(raw, "html.parser").get_text(" ")
    text = WHITESPACE_RE.sub(" ", text.replace(" ", " ")).strip()
    return text if len(text) >= MIN_DESCRIPTION_CHARS else None


def load_postings(db_path: str) -> pd.DataFrame:
    """Read active postings with their (possibly NULL) description HTML."""
    con = duckdb.connect(db_path, read_only=True)
    try:
        return con.sql(
            """
            SELECT j.job_id, j.source, j.source_slug, j.title, j.apply_url, j.department,
                   j.locations, j.remote, j.employment_type, j.posted_date, j.first_seen_date,
                   j.last_seen_date, j.is_active, d.description_html
            FROM stg_job j LEFT JOIN stg_job_description d USING (job_id)
            WHERE j.is_active
            """
        ).df()
    finally:
        con.close()


def draw_sample(df: pd.DataFrame, n_with: int, n_without: int, seed: int) -> pd.DataFrame:
    """Sample postings with a description from every source and some without one."""
    with_desc = df[df["description_text"].notna()]
    # Spread n_with over sources in proportion to their size, at least 10 per source.
    shares = with_desc["source"].value_counts(normalize=True)
    quotas = (shares * n_with).round().astype(int).clip(lower=10)
    parts = [
        g.sample(min(len(g), quotas[src]), random_state=seed)
        for src, g in with_desc.groupby("source")
    ]
    without = df[df["description_text"].isna() & df["source"].isin(NO_DESCRIPTION_SOURCES)]
    parts.append(without.sample(min(len(without), n_without), random_state=seed))
    return pd.concat(parts, ignore_index=True).sort_values("job_id", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=DEFAULT_DB, help="one-day staging DuckDB file")
    parser.add_argument("--with-description", type=int, default=240)
    parser.add_argument("--without-description", type=int, default=60)
    args = parser.parse_args()
    setup_logging()
    settings = load_settings()

    df = load_postings(str(project_path(args.db)))
    df["description_text"] = df["description_html"].map(html_to_text)
    df = df.drop(columns="description_html")
    df["company_id"] = df["source"] + ":" + df["source_slug"]
    # Stand-in name until S3 sets real ones. Workday slugs are "tenant/wdN/site", e.g.
    # "nvidia/wd5/nvidiaexternalcareersite"; the tenant is the company.
    df["company_name"] = df["source_slug"].where(df["source"] != "workday", df["source_slug"].str.split("/").str[0])
    logger.info(
        "Active postings: %d, with description text: %d",
        len(df), df["description_text"].notna().sum(),
    )

    sample = draw_sample(df, args.with_description, args.without_description, settings["extract"]["review"]["seed"])
    out_dir = project_path(PILOT_DIR)
    write_parquet(sample, out_dir / "jobs_sample.parquet")
    cleaned = sample[["job_id", "title", "description_text", "company_name", "department"]].copy()
    cleaned["description_text"] = cleaned["description_text"].fillna("")
    write_parquet(cleaned, out_dir / "cleaned_postings.parquet")

    summary = sample.groupby("source").agg(
        postings=("job_id", "size"), with_description=("description_text", "count")
    )
    logger.info("Sample by source:\n%s", summary.to_string())
    logger.info("Wrote %d jobs and %d cleaned postings to %s", len(sample), len(cleaned), out_dir)


if __name__ == "__main__":
    main()
