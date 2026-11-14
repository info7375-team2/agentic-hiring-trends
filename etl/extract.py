"""S1 extract and filter: read snapshots, resolve duplicate rows, apply the SWE and US filters.

Reads every column except `description_html` (it is about 95% of the file bytes; S2 reads
descriptions only where needed). Rules: docs/design.md sections 1 and 6; patterns:
`filters` in config/settings.yaml.

Run:
    python -m etl.extract --review                    # review the filters on one date
    python -m etl.extract --review --date 2026-10-01

The review mode writes CSV files to `data/extract/review/<date>/` so the filter patterns can
be checked against real titles and locations before the full extract runs.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from etl.common import (
    date_glob,
    get_connection,
    load_settings,
    project_path,
    query_with_retry,
    setup_logging,
)

logger = logging.getLogger(__name__)

# Exact duplicate rows are collapsed while reading; `copies` keeps the raw row count.
SNAPSHOT_QUERY = """
WITH raw AS (
    SELECT * EXCLUDE (description_html)
    FROM read_parquet(?, hive_partitioning = true, union_by_name = true)
)
SELECT *, count(*) AS copies
FROM raw
GROUP BY ALL
"""

TITLE_KEPT = "kept"
TITLE_EXCLUDED = "excluded"
TITLE_NOT_INCLUDED = "not_included"

LOC_US = "us"
LOC_US_STATE_CODE_ONLY = "us_state_code_only"
LOC_US_CITY = "us_city"
LOC_REMOTE_UNSPECIFIED = "remote_unspecified"
LOC_PLACEHOLDER = "placeholder"
LOC_NON_US = "non_us"
LOC_MISSING = "missing"
US_STATUSES = {LOC_US, LOC_US_STATE_CODE_ONLY, LOC_US_CITY}


# --- Reading and duplicate resolution -------------------------------------------------


def read_snapshot(con: duckdb.DuckDBPyConnection, dataset_path: str, snapshot: date) -> pd.DataFrame:
    """Read one snapshot without `description_html`; exact duplicate rows are collapsed."""
    rows = query_with_retry(con, SNAPSHOT_QUERY, [date_glob(dataset_path, snapshot)])
    logger.info(
        "Read %s: %d raw rows, %d distinct rows, %d ids",
        snapshot, int(rows["copies"].sum()), len(rows), rows["id"].nunique(),
    )
    return rows


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, np.ndarray)):
        return False
    if isinstance(value, float):
        return math.isnan(value)
    return bool(pd.isna(value))


def _as_list(value: Any) -> list[str]:
    """Normalize a `locations` value (list, array or null) to a list of strings."""
    if _is_missing(value):
        return []
    return [str(v) for v in value if not _is_missing(v)]


def most_common(values: pd.Series) -> Any:
    """Most common non-null value; ties go to the smallest value. All null gives None."""
    present = [v for v in values if not _is_missing(v)]
    if not present:
        return None
    counts = Counter(present)
    top = max(counts.values())
    return min(v for v, n in counts.items() if n == top)


def _resolve_group(group: pd.DataFrame) -> dict[str, Any]:
    record = {col: most_common(group[col]) for col in group.columns if col != "locations"}
    merged = {loc for value in group["locations"] for loc in _as_list(value)}
    record["locations"] = sorted(merged)
    return record


def resolve_snapshot(rows: pd.DataFrame) -> pd.DataFrame:
    """Return one row per `id` (design.md section 6, conflicting values within one snapshot).

    Each field takes its most common non-null value across the id's rows, ties broken by
    the smallest value; `locations` is the sorted union of all rows' locations.
    """
    rows = rows.drop(columns=["copies"])
    sizes = rows.groupby("id")["id"].transform("size")
    single = rows[sizes == 1].copy()
    single["locations"] = single["locations"].map(_as_list)
    multi = rows[sizes > 1]
    if multi.empty:
        return single.reset_index(drop=True)
    resolved = pd.DataFrame(
        [_resolve_group(group) for _, group in multi.groupby("id", sort=False)],
        columns=rows.columns,
    )
    logger.info("Resolved %d ids that had several rows (%d rows)", len(resolved), len(multi))
    return pd.concat([single, resolved], ignore_index=True).sort_values("id", ignore_index=True)


# --- Filters ------------------------------------------------------------------------


@dataclass(frozen=True)
class Filters:
    include: list[re.Pattern[str]]
    exclude: list[re.Pattern[str]]
    us: list[re.Pattern[str]]
    not_us: re.Pattern[str]
    state_code: re.Pattern[str]
    city: re.Pattern[str]
    remote_unspecified: re.Pattern[str]
    placeholder: re.Pattern[str]
    url_sources: frozenset[str]
    url_location: re.Pattern[str]
    url_state_code: re.Pattern[str]


def compile_filters(filters: dict[str, Any]) -> Filters:
    """Compile the `filters` section of config/settings.yaml."""
    title = filters["swe_title"]
    location = filters["us_location"]
    codes = "|".join(location["state_codes"])
    cities = "|".join(re.escape(c) for c in location["cities"])
    return Filters(
        include=[re.compile(p, re.IGNORECASE) for p in title["include"]],
        exclude=[re.compile(p, re.IGNORECASE) for p in title["exclude"]],
        us=[re.compile(p) for p in location["patterns"]],
        not_us=re.compile(location["not_us"]),
        # ", TX" but not ", TN, India": the code must not be followed by another comma part.
        state_code=re.compile(rf",\s*({codes})\b(?!\s*,)"),
        city=re.compile(rf"\b({cities})\b"),
        remote_unspecified=re.compile(location["remote_unspecified"]),
        placeholder=re.compile(location["placeholder"]),
        url_sources=frozenset(location["url_location"]["sources"]),
        url_location=re.compile(location["url_location"]["pattern"]),
        url_state_code=re.compile(rf"\b({codes})\b"),
    )


def classify_title(title: Any, f: Filters) -> tuple[str, str | None]:
    """Return (status, first matching exclude pattern). Exclude is applied after include."""
    if _is_missing(title) or not any(p.search(title) for p in f.include):
        return TITLE_NOT_INCLUDED, None
    for pattern in f.exclude:
        if pattern.search(title):
            return TITLE_EXCLUDED, pattern.pattern
    return TITLE_KEPT, None


def classify_location(location: str, f: Filters) -> str:
    """Classify one location string, in the order documented in config/settings.yaml."""
    if any(p.search(location) for p in f.us):
        return LOC_US
    if f.not_us.search(location):
        return LOC_NON_US
    if f.state_code.search(location):
        return LOC_US_STATE_CODE_ONLY
    if f.city.search(location):
        return LOC_US_CITY
    if f.remote_unspecified.search(location):
        return LOC_REMOTE_UNSPECIFIED
    if f.placeholder.search(location):
        return LOC_PLACEHOLDER
    return LOC_NON_US


def classify_job_locations(statuses: list[str]) -> str:
    """A posting is US when at least one location is US (by name, state code or city).

    Otherwise it is non-US if any location is a non-US place; postings whose locations
    are only "Remote" and/or placeholders are reported separately.
    """
    if not statuses:
        return LOC_MISSING
    if US_STATUSES.intersection(statuses):
        return LOC_US
    if LOC_NON_US in statuses:
        return LOC_NON_US
    if LOC_REMOTE_UNSPECIFIED in statuses:
        return LOC_REMOTE_UNSPECIFIED
    return LOC_PLACEHOLDER


def location_from_url(apply_url: Any, f: Filters) -> str | None:
    """Primary location from a Workday job URL, e.g. "Seattle WA USA"; None if absent."""
    if _is_missing(apply_url):
        return None
    match = f.url_location.search(apply_url)
    if not match:
        return None
    return re.sub(r"[-\s]+", " ", match.group(1)).strip() or None


def classify_url_location(text: str, f: Filters) -> str:
    """Classify a location taken from a URL (no commas, so state codes are plain words)."""
    if any(p.search(text) for p in f.us):
        return LOC_US
    if f.not_us.search(text):
        return LOC_NON_US
    if f.url_state_code.search(text) or f.city.search(text):
        return LOC_US
    return LOC_NON_US


def apply_filters(jobs: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Add title_status, exclude_rule, location_status, location_basis and is_target.

    `location_basis` is "locations", or "apply_url" when only placeholders were listed and
    the location was read from the job URL (`url_location` in settings).
    """
    jobs = jobs.copy()
    title_cache = {t: classify_title(t, f) for t in jobs["title"].dropna().unique()}
    title_result = jobs["title"].map(lambda t: title_cache.get(t, (TITLE_NOT_INCLUDED, None)))
    jobs["title_status"] = title_result.map(lambda r: r[0])
    jobs["exclude_rule"] = title_result.map(lambda r: r[1])

    loc_cache: dict[str, str] = {}

    def job_status(locations: list[str]) -> str:
        statuses = []
        for loc in locations:
            if loc not in loc_cache:
                loc_cache[loc] = classify_location(loc, f)
            statuses.append(loc_cache[loc])
        return classify_job_locations(statuses)

    jobs["location_status"] = jobs["locations"].map(job_status)
    jobs["location_basis"] = "locations"
    jobs["url_location"] = None
    fallback = (jobs["location_status"] == LOC_PLACEHOLDER) & jobs["source"].isin(f.url_sources)
    if fallback.any():
        url_locs = jobs.loc[fallback, "apply_url"].map(lambda u: location_from_url(u, f))
        jobs.loc[fallback, "url_location"] = url_locs
        found = url_locs.dropna()
        jobs.loc[found.index, "location_status"] = found.map(lambda t: classify_url_location(t, f))
        jobs.loc[found.index, "location_basis"] = "apply_url"
    jobs["is_target"] = (jobs["title_status"] == TITLE_KEPT) & (jobs["location_status"] == LOC_US)
    return jobs


# --- Review output ------------------------------------------------------------------


def _top_titles(jobs: pd.DataFrame, top_n: int, extra: list[str] | None = None) -> pd.DataFrame:
    keys = ["title", *(extra or [])]
    return (
        jobs.groupby(keys, dropna=False)
        .agg(jobs=("id", "size"), sources=("source", lambda s: ",".join(sorted(set(s)))))
        .reset_index()
        .sort_values(["jobs", "title"], ascending=[False, True])
        .head(top_n)
    )


def _location_table(swe_jobs: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """One row per location string used by SWE-title postings, with its classification."""
    exploded = swe_jobs[["id", "source", "locations"]].explode("locations").dropna(subset=["locations"])
    table = (
        exploded.groupby("locations")
        .agg(jobs=("id", "nunique"), sources=("source", lambda s: ",".join(sorted(set(s)))))
        .reset_index()
        .rename(columns={"locations": "location"})
    )
    table["status"] = table["location"].map(lambda loc: classify_location(loc, f))
    return table.sort_values(["jobs", "location"], ascending=[False, True])


def build_review_summary(rows: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """Counts per source at each step: raw rows → ids → SWE title → US location."""
    raw = rows.groupby("source").agg(raw_rows=("copies", "sum"), distinct_rows=("id", "size"))
    swe = jobs[jobs["title_status"] == TITLE_KEPT]
    counts = pd.DataFrame({
        "jobs": jobs.groupby("source").size(),
        "swe_title": swe.groupby("source").size(),
        "swe_excluded_by_rule": jobs[jobs["title_status"] == TITLE_EXCLUDED].groupby("source").size(),
        "swe_us": swe[swe["location_status"] == LOC_US].groupby("source").size(),
        "swe_us_from_url": swe[
            (swe["location_status"] == LOC_US) & (swe["location_basis"] == "apply_url")
        ].groupby("source").size(),
        "swe_remote_unspecified": swe[swe["location_status"] == LOC_REMOTE_UNSPECIFIED].groupby("source").size(),
        "swe_placeholder": swe[swe["location_status"] == LOC_PLACEHOLDER].groupby("source").size(),
        "swe_no_location": swe[swe["location_status"] == LOC_MISSING].groupby("source").size(),
        "swe_non_us": swe[swe["location_status"] == LOC_NON_US].groupby("source").size(),
    })
    summary = raw.join(counts, how="outer").fillna(0).astype(int)
    summary.loc["total"] = summary.sum()
    summary["swe_pct_of_jobs"] = (100 * summary["swe_title"] / summary["jobs"]).round(1)
    summary["us_pct_of_swe"] = (100 * summary["swe_us"] / summary["swe_title"]).round(1)
    return summary.reset_index(names="source")


def write_review(
    out_dir: Path, rows: pd.DataFrame, jobs: pd.DataFrame, f: Filters, review: dict[str, Any]
) -> pd.DataFrame:
    """Write the review CSVs and return the per-source summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    top_n = review["top_n"]
    near_miss = re.compile(review["near_miss"])
    swe = jobs[jobs["title_status"] == TITLE_KEPT]
    targets = jobs[jobs["is_target"]]
    not_included = jobs[jobs["title_status"] == TITLE_NOT_INCLUDED]
    near = not_included[not_included["title"].fillna("").map(lambda t: bool(near_miss.search(t)))]
    sample_size = min(review["sample_size"], len(swe))
    locations = _location_table(swe, f)

    tables = {
        "summary": build_review_summary(rows, jobs),
        "titles_kept": _top_titles(swe, top_n),
        "titles_kept_sample": swe.sample(n=sample_size, random_state=review["seed"])[
            ["title", "source", "source_slug", "locations", "location_status"]
        ].sort_values("title"),
        # Postings that pass both filters, i.e. what the extract will keep
        "targets_sample": targets.sample(n=min(review["sample_size"], len(targets)), random_state=review["seed"])[
            ["title", "source", "source_slug", "locations", "location_basis", "url_location"]
        ].sort_values("title"),
        "titles_excluded": _top_titles(jobs[jobs["title_status"] == TITLE_EXCLUDED], top_n, ["exclude_rule"]),
        "exclude_rule_counts": (
            jobs[jobs["title_status"] == TITLE_EXCLUDED]
            .groupby("exclude_rule").size().rename("jobs").reset_index()
            .sort_values("jobs", ascending=False)
        ),
        "titles_near_miss": _top_titles(near, top_n),
        "locations_us": locations[locations["status"] == LOC_US].head(top_n),
        "locations_state_code_only": locations[locations["status"] == LOC_US_STATE_CODE_ONLY].head(top_n),
        "locations_us_city": locations[locations["status"] == LOC_US_CITY].head(top_n),
        "locations_remote_unspecified": locations[locations["status"] == LOC_REMOTE_UNSPECIFIED].head(top_n),
        "locations_placeholder": locations[locations["status"] == LOC_PLACEHOLDER].head(top_n),
        "locations_non_us": locations[locations["status"] == LOC_NON_US].head(top_n),
        "url_locations": (
            swe[swe["location_basis"] == "apply_url"]
            .groupby(["url_location", "location_status"]).size().rename("jobs").reset_index()
            .sort_values(["jobs", "url_location"], ascending=[False, True]).head(top_n)
        ),
    }
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    logger.info("Wrote %d review files to %s", len(tables), out_dir)
    return tables["summary"]


def run_review(snapshot: date) -> None:
    settings = load_settings()
    f = compile_filters(settings["filters"])
    con = get_connection()
    rows = read_snapshot(con, settings["dataset"]["path"], snapshot)
    jobs = apply_filters(resolve_snapshot(rows), f)
    out_dir = project_path(settings["paths"]["extract_dir"]) / "review" / snapshot.isoformat()
    summary = write_review(out_dir, rows, jobs, f, settings["extract"]["review"])
    logger.info("Review summary for %s:\n%s", snapshot, summary.to_string(index=False))


# --- CLI ----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review", action="store_true", help="review the filters on one date")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="review date (default: extract.review.date in settings)"
    )
    args = parser.parse_args()
    if not args.review:
        parser.error("only --review is implemented so far")
    return args


def main() -> None:
    setup_logging()
    args = parse_args()
    snapshot = args.date or load_settings()["extract"]["review"]["date"]
    run_review(snapshot)


if __name__ == "__main__":
    main()
