"""Manual review samples of the pipeline result (after S3).

Writes two CSV files to `data/clean/review/` (git-ignored) for checking by hand; the blank
columns at the end are filled with Y / N (and a note where useful):

- `sample_a_kept.csv`: postings kept in `clean_job` (duplicates left out), sampled per source
  in proportion to its size with a minimum per source. Checks the precision of the filters
  (is it a US software-engineering posting?) and the quality of the S3 text and company name.
- `sample_b_missed.csv`: postings of one snapshot that are in the US and whose title looks like
  an engineering role (`extract.review.near_miss`) but that the SWE title filter did not keep.
  Checks what the filters miss.

Sizes, seed and the snapshot date are in `clean.review` in config/settings.yaml; the same
settings give the same samples. Sample B reads one snapshot from Hugging Face without
descriptions (about a minute).

Run:
    python -m etl.review            # both samples
    python -m etl.review --only a   # sample A only (local, seconds)
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from etl.common import get_connection, load_settings, project_path, setup_logging
from etl.extract import (
    TITLE_KEPT, US_STATUSES, apply_filters, compile_filters, read_snapshot, resolve_snapshot,
)

logger = logging.getLogger(__name__)

TEXT_PREVIEW_CHARS = 300
CHECK_COLUMNS_A = ["is_swe", "is_us", "text_ok", "company_ok", "note"]
CHECK_COLUMNS_B = ["should_be_swe", "note"]


def allocate(sizes: pd.Series, total: int, minimum: int) -> pd.Series:
    """Sample size per group: proportional to size, at least `minimum` (or the whole group)."""
    alloc = (sizes / sizes.sum() * total).round().astype(int).clip(lower=minimum)
    alloc = alloc.combine(sizes, min)
    while alloc.sum() > total:  # minimums pushed the total up: take from the largest groups
        alloc[alloc.idxmax()] -= 1
    return alloc


def sample_a(con: duckdb.DuckDBPyConnection, size: int, minimum: int, seed: int) -> pd.DataFrame:
    kept = con.execute(
        """
        SELECT job_id, source, company_name, title, array_to_string(locations, ' | ') AS locations,
               apply_url, posted_month, has_description,
               left(replace(coalesce(description_text, ''), chr(10), ' / '), ?) AS description_start
        FROM clean_job WHERE duplicate_of IS NULL ORDER BY job_id
        """,
        [TEXT_PREVIEW_CHARS],
    ).df()
    alloc = allocate(kept["source"].value_counts(), size, minimum)
    parts = [
        kept[kept["source"] == source].sample(n=int(n), random_state=seed)
        for source, n in alloc.items()
    ]
    out = pd.concat(parts).sort_values(["source", "job_id"]).reset_index(drop=True)
    logger.info("Sample A: %d postings (%s)", len(out), ", ".join(f"{s} {n}" for s, n in alloc.items()))
    return out.assign(**{c: "" for c in CHECK_COLUMNS_A})


def sample_b(settings: dict, snapshot: date, size: int, seed: int) -> pd.DataFrame:
    f = compile_filters(settings["filters"])
    near_miss = re.compile(settings["extract"]["review"]["near_miss"])
    con = get_connection()
    jobs = apply_filters(resolve_snapshot(read_snapshot(con, settings["dataset"]["path"], snapshot)), f)
    con.close()
    candidates = jobs[
        (jobs["title_status"] != TITLE_KEPT)
        & jobs["location_status"].isin(US_STATUSES)
        & jobs["title"].fillna("").map(lambda t: bool(near_miss.search(t)))
    ].sort_values("id")  # the snapshot read has no fixed row order; sort so the seed decides
    out = candidates.sample(n=min(size, len(candidates)), random_state=seed)
    logger.info("Sample B: %d of %d US near-miss postings on %s", len(out), len(candidates), snapshot)
    out = out.assign(locations=out["locations"].map(lambda v: " | ".join(v)))
    out = out.rename(columns={"id": "job_id", "source_slug": "company_slug"})[
        ["job_id", "source", "company_slug", "title", "title_status", "exclude_rule", "locations", "apply_url"]
    ].sort_values(["title_status", "title"]).reset_index(drop=True)
    return out.assign(**{c: "" for c in CHECK_COLUMNS_B})


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig: opens cleanly in Excel
    logger.info("Wrote %s (%d rows)", path, len(frame))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["a", "b"], help="write one sample only")
    args = parser.parse_args()
    settings = load_settings()
    cfg = settings["clean"]["review"]
    out_dir = project_path(settings["paths"]["data_dir"]) / "clean" / "review"
    if args.only in (None, "a"):
        con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])), read_only=True)
        write_csv(sample_a(con, cfg["sample_size"], cfg["min_per_source"], cfg["seed"]), out_dir / "sample_a_kept.csv")
        con.close()
    if args.only in (None, "b"):
        frame = sample_b(settings, cfg["missed_date"], cfg["missed_sample_size"], cfg["seed"])
        write_csv(frame, out_dir / "sample_b_missed.csv")


if __name__ == "__main__":
    main()
