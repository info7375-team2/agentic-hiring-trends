"""S2 merge snapshots: one row per posting (`stg_job`) from the S1 table `snapshot_job`.

Rules (docs/design.md sections 4 and 6):
- `first_seen_date` / `last_seen_date`: first and last snapshot date the posting was seen;
  `n_snapshots`: number of snapshot dates it was seen on.
- `is_active`: seen on the latest snapshot date of its source (from `extract_stats`), so a
  source missing from the newest snapshot does not make all its postings look closed.
- `posted_at`: the earliest value by parsed instant (the original posting date; Greenhouse
  switched to first-published dates on 2026-04-28, and reposts move Ashby and Workday values
  later). `posted_date` is its calendar date as written in the source string.
- Other fields: the latest non-null value. Fields that belong together come from the same
  row: `locations` with `location_basis` and `url_location` (latest row), and the four
  `salary_*` fields (latest row with any salary value).

`stg_job` is rebuilt from `snapshot_job` on every run in one transaction, so re-running is
safe and gives the same result.

Descriptions go to `stg_job_description` (one row per `job_id`): the earliest non-null
`description_html` and the snapshot date it came from. `description_html` is about 95% of
the dataset bytes and cannot be filtered by `id` before download, so each (date, source)
partition is read only if some posting without a description appears on it and has not
been checked on that date yet. Partitions are processed in date order, so the first value
found is the earliest one. `checked_through` records the last date checked per posting;
each partition is committed in its own transaction, so an interrupted run resumes where it
stopped. Postings with no description on any of their dates keep NULL and are checked
again on each new snapshot while they stay open.

Run:
    python -m etl.merge                    # stg_job, then missing descriptions
    python -m etl.merge --no-descriptions  # stg_job only (local, seconds)
    python -m etl.merge --dry-run          # list the partitions that would be read
    python -m etl.merge --limit-dates 3    # read descriptions for the first 3 dates only
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date

import duckdb
from tqdm import tqdm

from etl.common import get_connection, load_settings, project_path, query_with_retry, setup_logging

logger = logging.getLogger(__name__)

STG_JOB_COLUMNS: dict[str, str] = {
    "job_id": "VARCHAR",
    "source": "VARCHAR",
    "source_slug": "VARCHAR",
    "title": "VARCHAR",
    "apply_url": "VARCHAR",
    "employment_type": "VARCHAR",
    "department": "VARCHAR",
    "locations": "VARCHAR[]",
    "location_basis": "VARCHAR",
    "url_location": "VARCHAR",
    "remote": "BOOLEAN",
    "posted_at": "VARCHAR",
    "posted_date": "DATE",
    "updated_at": "VARCHAR",
    "salary_min": "DOUBLE",
    "salary_max": "DOUBLE",
    "salary_currency": "VARCHAR",
    "salary_period": "VARCHAR",
    "first_seen_date": "DATE",
    "last_seen_date": "DATE",
    "n_snapshots": "INTEGER",
    "is_active": "BOOLEAN",
}

# Fields that take their latest non-null value independently.
LATEST_NON_NULL_FIELDS = ["source_slug", "title", "apply_url", "employment_type", "department", "remote", "updated_at"]
SALARY_FIELDS = ["salary_min", "salary_max", "salary_currency", "salary_period"]


def _latest_non_null(field: str) -> str:
    return f"arg_max({field}, date) FILTER (WHERE {field} IS NOT NULL) AS {field}"


def build_query() -> str:
    """SELECT that turns `snapshot_job` into one row per `id` with the `stg_job` columns."""
    latest = ",\n        ".join(_latest_non_null(f) for f in LATEST_NON_NULL_FIELDS)
    any_salary = " OR ".join(f"{f} IS NOT NULL" for f in SALARY_FIELDS)
    salary_struct = ", ".join(f"{f} := {f}" for f in SALARY_FIELDS)
    return f"""
    WITH source_latest AS (
        SELECT source, max(date) AS latest_date FROM extract_stats GROUP BY source
    ),
    merged AS (
        SELECT
            id AS job_id,
            any_value(source) AS source,
            {latest},
            arg_max(struct_pack(locations := locations, location_basis := location_basis,
                                url_location := url_location), date) AS loc,
            arg_max(struct_pack({salary_struct}), date) FILTER (WHERE {any_salary}) AS sal,
            -- Earliest posting time; ties between equal instants go to the smallest string.
            min(struct_pack(ts := try_cast(posted_at AS TIMESTAMPTZ), s := posted_at))
                FILTER (WHERE posted_at IS NOT NULL) AS posted,
            min(date) AS first_seen_date,
            max(date) AS last_seen_date,
            count(*) AS n_snapshots
        FROM snapshot_job
        GROUP BY id
    )
    SELECT
        m.job_id, m.source, m.source_slug, m.title, m.apply_url, m.employment_type, m.department,
        m.loc.locations, m.loc.location_basis, m.loc.url_location,
        m.remote,
        m.posted.s AS posted_at,
        try_cast(left(m.posted.s, 10) AS DATE) AS posted_date,
        m.updated_at,
        m.sal.salary_min, m.sal.salary_max, m.sal.salary_currency, m.sal.salary_period,
        m.first_seen_date, m.last_seen_date, m.n_snapshots,
        m.last_seen_date = l.latest_date AS is_active
    FROM merged m
    JOIN source_latest l USING (source)
    ORDER BY m.job_id
    """


def build_stg_job(con: duckdb.DuckDBPyConnection) -> int:
    """Rebuild `stg_job` from `snapshot_job` in one transaction. Returns the row count."""
    columns = ", ".join(f"{name} {typ}" for name, typ in STG_JOB_COLUMNS.items())
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(f"CREATE OR REPLACE TABLE stg_job ({columns}, PRIMARY KEY (job_id))")
        con.execute(f"INSERT INTO stg_job ({', '.join(STG_JOB_COLUMNS)}) {build_query()}")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    rows = con.execute("SELECT count(*) FROM stg_job").fetchall()[0][0]
    logger.info("Rebuilt stg_job: %d postings", rows)
    return rows


# --- Descriptions -------------------------------------------------------------------

STG_JOB_DESCRIPTION_COLUMNS: dict[str, str] = {
    "job_id": "VARCHAR",
    "description_html": "VARCHAR",
    "description_date": "DATE",
    "checked_through": "DATE",
}

# Non-empty descriptions of the candidate postings in one partition. Several rows of one id
# (repeated scrape runs) resolve to the most common value, ties to the smallest
# (docs/design.md section 6).
DESCRIPTION_QUERY = """
WITH raw AS (
    SELECT id, description_html
    FROM read_parquet(?, hive_partitioning = true, union_by_name = true)
    WHERE description_html IS NOT NULL AND trim(description_html) <> ''
      AND id IN (SELECT id FROM description_candidates)
),
counted AS (
    SELECT id, description_html, count(*) AS n FROM raw GROUP BY ALL
)
SELECT id, description_html
FROM counted
QUALIFY row_number() OVER (PARTITION BY id ORDER BY n DESC, description_html) = 1
"""

# Postings that still need a description, on dates not checked yet.
PENDING_PAIRS_QUERY = """
SELECT s.date, s.source, count(*) AS candidates
FROM snapshot_job s
JOIN stg_job_description d ON d.job_id = s.id
WHERE d.description_html IS NULL AND (d.checked_through IS NULL OR s.date > d.checked_through)
GROUP BY ALL
ORDER BY s.date, s.source
"""


def partition_glob(dataset_path: str, snapshot: date, source: str) -> str:
    """Restrict the dataset glob to one snapshot date and source."""
    return dataset_path.replace("date=*", f"date={snapshot.isoformat()}").replace(
        "source=*", f"source={source}"
    )


def sync_description_rows(con: duckdb.DuckDBPyConnection) -> None:
    """Create `stg_job_description` and align its rows with `stg_job` (one per job_id)."""
    columns = ", ".join(f"{name} {typ}" for name, typ in STG_JOB_DESCRIPTION_COLUMNS.items())
    con.execute(f"CREATE TABLE IF NOT EXISTS stg_job_description ({columns}, PRIMARY KEY (job_id))")
    con.execute("BEGIN TRANSACTION")
    try:
        removed = con.execute(
            "DELETE FROM stg_job_description WHERE job_id NOT IN (SELECT job_id FROM stg_job)"
        ).fetchall()[0][0]
        added = con.execute(
            "INSERT INTO stg_job_description (job_id) SELECT job_id FROM stg_job "
            "WHERE job_id NOT IN (SELECT job_id FROM stg_job_description)"
        ).fetchall()[0][0]
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    logger.info("stg_job_description: %d postings added, %d removed (no longer in stg_job)", added, removed)


def pending_pairs(con: duckdb.DuckDBPyConnection) -> list[tuple[date, str, int]]:
    """(date, source, candidate postings) partitions still to read, in date order."""
    return [(d, s, int(n)) for d, s, n in con.execute(PENDING_PAIRS_QUERY).fetchall()]


def read_partition_descriptions(
    con: duckdb.DuckDBPyConnection, dataset_path: str, snapshot: date, source: str
) -> tuple[int, int]:
    """Read one partition and store the descriptions of its candidate postings.

    Returns (candidates, descriptions found). The remote read happens before the
    transaction (a failed request would abort it and break the rate-limit retry); the
    writes for the partition are committed together.
    """
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE description_candidates AS
        SELECT s.id FROM snapshot_job s
        JOIN stg_job_description d ON d.job_id = s.id
        WHERE s.date = ? AND s.source = ? AND d.description_html IS NULL
          AND (d.checked_through IS NULL OR d.checked_through < ?)
        """,
        [snapshot, source, snapshot],
    )
    # Earlier partitions of this run may already have filled every candidate.
    if con.execute("SELECT count(*) FROM description_candidates").fetchall()[0][0] == 0:
        return 0, 0
    found = query_with_retry(con, DESCRIPTION_QUERY, [partition_glob(dataset_path, snapshot, source)])
    con.execute("BEGIN TRANSACTION")
    try:
        con.register("found_descriptions", found)
        try:
            con.execute(
                """
                UPDATE stg_job_description AS d
                SET description_html = f.description_html, description_date = ?
                FROM found_descriptions f WHERE d.job_id = f.id
                """,
                [snapshot],
            )
        finally:
            con.unregister("found_descriptions")
        candidates = con.execute(
            """
            UPDATE stg_job_description SET checked_through = ?
            WHERE job_id IN (SELECT id FROM description_candidates)
            """,
            [snapshot],
        ).fetchall()[0][0]
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return int(candidates), len(found)


def run_descriptions(
    con: duckdb.DuckDBPyConnection, dataset_path: str, dry_run: bool, limit_dates: int | None
) -> None:
    """Read missing descriptions partition by partition (see module docstring)."""
    sync_description_rows(con)
    pairs = pending_pairs(con)
    dates = sorted({d for d, _, _ in pairs})
    if limit_dates is not None:
        dates = dates[:limit_dates]
        pairs = [p for p in pairs if p[0] in set(dates)]
    by_source: dict[str, int] = {}
    for _, source, _ in pairs:
        by_source[source] = by_source.get(source, 0) + 1
    logger.info(
        "%d partitions to read on %d dates (%s)",
        len(pairs), len(dates), ", ".join(f"{s}: {n}" for s, n in sorted(by_source.items())) or "none",
    )
    if dry_run:
        for snapshot, source, n in pairs:
            logger.info("would read %s %s (%d candidate postings)", snapshot, source, n)
        return
    start = time.monotonic()
    read = 0
    for snapshot, source, _ in tqdm(pairs, desc="partitions", unit="partition"):
        candidates, found = read_partition_descriptions(con, dataset_path, snapshot, source)
        read += candidates > 0
        logger.debug("%s %s: %d candidates, %d descriptions", snapshot, source, candidates, found)
    if pairs:
        logger.info(
            "Read %d partitions (%d skipped: no candidates left) in %.1f min",
            read, len(pairs) - read, (time.monotonic() - start) / 60,
        )


def description_report(con: duckdb.DuckDBPyConnection) -> str:
    """Description coverage by source."""
    df = con.execute(
        """
        SELECT j.source,
               count(*) AS postings,
               count(d.description_html) AS with_description,
               round(100.0 * count(d.description_html) / count(*), 1) AS pct,
               count(*) FILTER (WHERE d.description_date = j.first_seen_date) AS from_first_seen_date,
               count(*) FILTER (WHERE d.description_html IS NULL
                                AND (d.checked_through IS NULL OR d.checked_through < j.last_seen_date))
                   AS not_fully_checked
        FROM stg_job j LEFT JOIN stg_job_description d USING (job_id)
        GROUP BY ROLLUP (j.source) ORDER BY j.source NULLS LAST
        """
    ).df()
    df["source"] = df["source"].fillna("total")
    return df.to_string(index=False)


# --- Checks -------------------------------------------------------------------------


def _scalar(con: duckdb.DuckDBPyConnection, query: str) -> int:
    return con.execute(query).fetchall()[0][0]


def check_stg_job(con: duckdb.DuckDBPyConnection) -> bool:
    """Log consistency checks against `snapshot_job`; return False if any check fails."""
    checks = {
        "row count equals distinct ids in snapshot_job": (
            "SELECT (SELECT count(*) FROM stg_job) = (SELECT count(DISTINCT id) FROM snapshot_job)"
        ),
        "first_seen_date <= last_seen_date": (
            "SELECT count(*) = 0 FROM stg_job WHERE first_seen_date > last_seen_date"
        ),
        "is_active equals ids on each source's latest snapshot": """
            SELECT (SELECT count(*) FROM stg_job WHERE is_active) = (
                SELECT count(*) FROM snapshot_job s
                JOIN (SELECT source, max(date) AS d FROM extract_stats GROUP BY source) l
                  ON s.source = l.source AND s.date = l.d)
        """,
        "every non-null posted_at was parsed": (
            "SELECT count(*) = 0 FROM stg_job WHERE posted_at IS NOT NULL AND posted_date IS NULL"
        ),
    }
    ok = True
    for name, query in checks.items():
        passed = bool(_scalar(con, query))
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: %s", "passed" if passed else "FAILED", name)
    return ok


def posted_year_report(con: duckdb.DuckDBPyConnection, headline_sources: list[str]) -> str:
    """Postings by `posted_date` year (before 2023 and missing grouped), all and headline sources."""
    df = con.execute(
        """
        SELECT
            CASE WHEN posted_date IS NULL THEN 'none'
                 WHEN year(posted_date) < 2023 THEN 'before 2023'
                 ELSE year(posted_date)::VARCHAR END AS posted_year,
            count(*) AS all_sources,
            count(*) FILTER (WHERE list_contains(?, source)) AS headline_sources
        FROM stg_job GROUP BY 1 ORDER BY 1
        """,
        [headline_sources],
    ).df()
    return df.to_string(index=False)


def posted_year_by_source(con: duckdb.DuckDBPyConnection) -> str:
    df = con.execute(
        """
        PIVOT (
            SELECT source,
                   CASE WHEN posted_date IS NULL THEN 'none'
                        WHEN year(posted_date) < 2023 THEN 'before_2023'
                        ELSE year(posted_date)::VARCHAR END AS posted_year
            FROM stg_job
        ) ON posted_year USING count(*) GROUP BY source ORDER BY source
        """
    ).df()
    return df.to_string(index=False)


# --- CLI ----------------------------------------------------------------------------


def run_merge(descriptions: bool, dry_run: bool, limit_dates: int | None) -> None:
    settings = load_settings()
    db_path = project_path(settings["paths"]["staging_db"])
    # The remote reads need httpfs and the Hugging Face secret; stg_job alone does not.
    con = get_connection(db_path) if descriptions else duckdb.connect(str(db_path))
    # Parsing offsets into instants must not depend on the machine's time zone.
    con.execute("SET TimeZone = 'UTC'")
    build_stg_job(con)
    ok = check_stg_job(con)
    logger.info("Postings by posted_at year:\n%s", posted_year_report(con, settings["trends"]["headline_sources"]))
    logger.info("Postings by source and posted_at year:\n%s", posted_year_by_source(con))
    if descriptions:
        run_descriptions(con, settings["dataset"]["path"], dry_run, limit_dates)
        logger.info("Description coverage:\n%s", description_report(con))
    con.close()
    if not ok:
        raise SystemExit("stg_job checks failed; see the log above")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-descriptions", action="store_true", help="build stg_job only")
    parser.add_argument("--dry-run", action="store_true", help="list description partitions without reading")
    parser.add_argument("--limit-dates", type=int, help="read descriptions for at most this many dates")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    settings = load_settings()
    descriptions = settings["merge"]["descriptions"]["enabled"] and not args.no_descriptions
    run_merge(descriptions, args.dry_run, args.limit_dates)


if __name__ == "__main__":
    main()
