"""S6 aggregate: merged seniority, trend documents, co-occurrence, company and role counts, graph files.

Rules (docs/design.md sections 5 and 6; settings in `aggregate`, `trends`, `thresholds` and
`scope.mom_first_seen_cutoff` of config/settings.yaml):
- `seniority`: the title level (`classify_job.title_seniority`), else the LLM level
  (`llm_seniority.parquet`, read only for postings with a description and no title level), else
  Unknown. `min_years_experience` only comes with an LLM level.
- Every aggregate uses postings with `duplicate_of` NULL and a posting year (`posted_month`) from
  `aggregate.first_year` to the year of the latest snapshot.
- Trends (`agg_skill_trend`, `agg_category_trend`): postings with a description from the headline
  sources (`trends.headline_sources`). Periods: posting years, and months from
  `aggregate.month_series_start` to the latest complete month; months from the cutoff month on
  count only postings first seen after `scope.mom_first_seen_cutoff`. Segments: all, role family,
  seniority. Cells under `thresholds.min_prevalence_denominator` postings are not written; cells
  with no posting of a subject are written with job_count 0.
- Co-occurrence (`agg_cooccurrence`), company-skill (`agg_company_skill`) and role-skill
  (`agg_role_skill`, per seniority): postings with a description, all sources, per posting year.
  Pairs need `thresholds.min_cooccurrence_shared_postings` shared postings; lift =
  count * N / (n_a * n_b), N = postings with a description in that year.
- Company-role (`agg_company_role`): all postings, with or without a description (role family
  comes from the title).
- `agg_company`: per company, postings with `duplicate_of` NULL of any year (`job_count`) and
  those with a description and an AI skill (`ai_job_count`).
- Graph files (docs/data_contract.md): `graph_vertices.parquet` and `graph_edges.parquet` in
  `data/exchange/`, with prefixed ids for Role / Skill / SkillCategory (`role:`, `skill:`, `cat:`)
  and the original `company_id` for Company.

Trend ids are the raw `{subject_id}|{period}|{period_type}|{segment_type}={segment_value}`; S7
encodes them with `shared.cosmos_ids`. Every table and file is rebuilt on each run.

Run:
    python -m etl.aggregate
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

from etl.common import load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

SENIORITY_VALUES = ("Intern", "Entry", "Mid", "Senior", "Staff+", "Unknown")
LLM_SENIORITY_VALUES = ("Entry", "Mid", "Senior", "Staff+", "Unknown")
AI_ANY = "ai_any"
AI_ANY_EXCL_MLOPS = "ai_any_excl_mlops"
MLOPS_CATEGORY = "ml_mlops"

AGG_TABLES = (
    "job_seniority", "agg_skill_trend", "agg_category_trend", "agg_cooccurrence",
    "agg_company_skill", "agg_role_skill", "agg_company_role", "agg_company",
)


@dataclass(frozen=True)
class AggregateConfig:
    first_year: int
    last_year: int
    month_start: str        # YYYY-MM, first month of the month series
    last_month: str         # YYYY-MM, latest complete month
    cutoff: date            # scope.mom_first_seen_cutoff
    headline_sources: tuple[str, ...]
    min_denominator: int
    min_shared: int
    min_uses: int
    ai_any: bool
    role_families: tuple[str, ...]

    @property
    def cutoff_month(self) -> str:
        return self.cutoff.strftime("%Y-%m")

    @classmethod
    def from_settings(cls, settings: dict[str, Any], latest_snapshot: date) -> AggregateConfig:
        agg = settings["aggregate"]
        classify = settings["classify"]
        families = [r["name"] for r in classify["role_family"]] + [classify["default_role_family"]]
        return cls(
            first_year=int(agg["first_year"]),
            last_year=latest_snapshot.year,
            month_start=_month(agg["month_series_start"]),
            last_month=last_complete_month(latest_snapshot),
            cutoff=settings["scope"]["mom_first_seen_cutoff"],
            headline_sources=tuple(settings["trends"]["headline_sources"]),
            min_denominator=int(settings["thresholds"]["min_prevalence_denominator"]),
            min_shared=int(settings["thresholds"]["min_cooccurrence_shared_postings"]),
            min_uses=int(agg["min_uses_job_count"]),
            ai_any=bool(agg["ai_any_series"]),
            role_families=tuple(dict.fromkeys(families)),
        )


def _month(value: Any) -> str:
    """YAML reads `2026-01` as a string; accept a date too."""
    return value.strftime("%Y-%m") if isinstance(value, date) else str(value)


def last_complete_month(latest_snapshot: date) -> str:
    """The latest month whose last day has a snapshot: 2026-10-31 -> 2026-10, 2026-11-12 -> 2026-10."""
    if (latest_snapshot + timedelta(days=1)).day == 1:
        return latest_snapshot.strftime("%Y-%m")
    return (latest_snapshot.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")


def latest_snapshot_date(con: duckdb.DuckDBPyConnection) -> date:
    latest = con.execute("SELECT max(date) FROM extract_stats").fetchone()[0]
    if latest is None:
        raise SystemExit("extract_stats is empty; run etl.extract first")
    return latest


def _replace_table(con: duckdb.DuckDBPyConnection, name: str, select: str, params: list[Any] | None = None,
                   primary_key: str | None = None) -> int:
    con.execute(f"CREATE OR REPLACE TABLE {name} AS {select}", params or [])
    if primary_key:
        con.execute(f"ALTER TABLE {name} ADD PRIMARY KEY ({primary_key})")
    return con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]


# --- Seniority -------------------------------------------------------------------------


def build_job_seniority(con: duckdb.DuckDBPyConnection, llm_path: Path) -> int:
    """`job_seniority` (PK job_id): seniority, seniority_source (title / llm / none), min_years_experience."""
    if not llm_path.exists():
        raise SystemExit(f"{llm_path} not found; get llm_seniority.parquet from the AI services step")
    bad = con.execute(
        "SELECT count(*) FROM read_parquet(?) WHERE seniority IS NULL OR seniority NOT IN "
        f"({', '.join('?' * len(LLM_SENIORITY_VALUES))})",
        [str(llm_path), *LLM_SENIORITY_VALUES],
    ).fetchone()[0]
    if bad:
        raise SystemExit(f"{llm_path}: {bad} rows with an unexpected seniority")
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE seniority_merge AS
        WITH llm AS (SELECT job_id, any_value(seniority) AS seniority,
                            any_value(min_years_experience) AS min_years_experience
                     FROM read_parquet(?) GROUP BY job_id),
        j AS (
            SELECT c.job_id, k.title_seniority,
                   k.title_seniority IS NULL AND c.has_description AS wants_llm,
                   l.job_id IS NOT NULL AS has_llm, l.seniority AS llm_seniority, l.min_years_experience
            FROM clean_job c JOIN classify_job k USING (job_id) LEFT JOIN llm l USING (job_id))
        SELECT job_id,
               coalesce(title_seniority, CASE WHEN wants_llm THEN llm_seniority END, 'Unknown') AS seniority,
               CASE WHEN title_seniority IS NOT NULL THEN 'title'
                    WHEN wants_llm AND has_llm THEN 'llm' ELSE 'none' END AS seniority_source,
               CAST(CASE WHEN wants_llm THEN min_years_experience END AS DOUBLE) AS min_years_experience,
               wants_llm AND NOT has_llm AS llm_missing
        FROM j
        """,
        [str(llm_path)],
    )
    missing = con.execute("SELECT count(*) FROM seniority_merge WHERE llm_missing").fetchone()[0]
    if missing:
        logger.warning("%d postings with a description and no title level have no LLM seniority yet; "
                       "they are Unknown until the next LLM run", missing)
    return _replace_table(
        con, "job_seniority",
        "SELECT job_id, seniority, seniority_source, min_years_experience FROM seniority_merge ORDER BY job_id",
        primary_key="job_id",
    )


# --- Posting population ----------------------------------------------------------------


def build_base(con: duckdb.DuckDBPyConnection, cfg: AggregateConfig) -> int:
    """Temp table `agg_base`: postings with duplicate_of NULL in the year range, with the fields
    every aggregate needs. `in_month` marks postings of the month series, `headline` the headline sources."""
    sources = ", ".join("?" * len(cfg.headline_sources))
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE agg_base AS
        SELECT c.job_id, c.company_id, c.source, c.has_description, k.role_family, s.seniority,
               substr(c.posted_month, 1, 4) AS year, c.posted_month,
               c.source IN ({sources}) AS headline,
               c.posted_month BETWEEN ? AND ?
                 AND (c.posted_month < ? OR c.first_seen_date > ?) AS in_month
        FROM clean_job c
        JOIN classify_job k USING (job_id)
        JOIN job_seniority s USING (job_id)
        WHERE c.duplicate_of IS NULL
          AND CAST(substr(c.posted_month, 1, 4) AS INTEGER) BETWEEN ? AND ?
        """,
        [*cfg.headline_sources, cfg.month_start, cfg.last_month, cfg.cutoff_month, cfg.cutoff,
         cfg.first_year, cfg.last_year],
    )
    # Skills of the population (bare ids) and their categories.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE agg_job_skill AS
        SELECT b.job_id, js.skill_id, d.category_id, d.is_ai_skill
        FROM agg_base b JOIN job_skill js USING (job_id) JOIN skill_dictionary d USING (skill_id)
        WHERE b.has_description
        """
    )
    return con.execute("SELECT count(*) FROM agg_base").fetchone()[0]


# --- Trends ----------------------------------------------------------------------------


def build_trends(con: duckdb.DuckDBPyConnection, cfg: AggregateConfig) -> tuple[int, int]:
    """`agg_skill_trend` and `agg_category_trend` in the trend document shape (docs/design.md section 5)."""
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE trend_job AS
        WITH base AS (SELECT * FROM agg_base WHERE has_description AND headline),
        periods AS (
            SELECT job_id, role_family, seniority, 'year' AS period_type, year AS period FROM base
            UNION ALL
            SELECT job_id, role_family, seniority, 'month', posted_month FROM base WHERE in_month)
        SELECT job_id, period_type, period, 'all' AS segment_type, 'all' AS segment_value FROM periods
        UNION ALL SELECT job_id, period_type, period, 'role_family', role_family FROM periods
        UNION ALL SELECT job_id, period_type, period, 'seniority', seniority FROM periods
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE trend_cell AS
        SELECT period_type, period, segment_type, segment_value, count(*) AS total_jobs
        FROM trend_job GROUP BY ALL HAVING count(*) >= ?
        """,
        [cfg.min_denominator],
    )
    skipped = con.execute(
        "SELECT count(*) FROM (SELECT 1 FROM trend_job GROUP BY period_type, period, segment_type, segment_value "
        "HAVING count(*) < ?)", [cfg.min_denominator],
    ).fetchone()[0]
    logger.info("Trend cells: %d written, %d under %d postings left out",
                con.execute("SELECT count(*) FROM trend_cell").fetchone()[0], skipped, cfg.min_denominator)

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE subject_skill AS
        SELECT 'skill:' || skill_id AS subject_id FROM skill_dictionary
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE job_subject_skill AS
        SELECT DISTINCT job_id, 'skill:' || skill_id AS subject_id FROM agg_job_skill
        """
    )
    categories = "SELECT 'cat:' || category_id AS subject_id FROM skill_category"
    job_categories = "SELECT DISTINCT job_id, 'cat:' || category_id AS subject_id FROM agg_job_skill"
    if cfg.ai_any:
        clash = con.execute("SELECT count(*) FROM skill_category WHERE category_id IN (?, ?)",
                            [AI_ANY, AI_ANY_EXCL_MLOPS]).fetchone()[0]
        if clash:
            raise SystemExit(f"skill_category already has {AI_ANY} / {AI_ANY_EXCL_MLOPS}")
        categories += f" UNION ALL SELECT 'cat:{AI_ANY}' UNION ALL SELECT 'cat:{AI_ANY_EXCL_MLOPS}'"
        job_categories += (
            f" UNION SELECT DISTINCT job_id, 'cat:{AI_ANY}' FROM agg_job_skill WHERE is_ai_skill"
            f" UNION SELECT DISTINCT job_id, 'cat:{AI_ANY_EXCL_MLOPS}' FROM agg_job_skill"
            f" WHERE is_ai_skill AND category_id <> '{MLOPS_CATEGORY}'"
        )
    con.execute(f"CREATE OR REPLACE TEMP TABLE subject_category AS {categories}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE job_subject_category AS {job_categories}")

    counts = []
    for table, key, subjects, job_subjects in (
        ("agg_skill_trend", "skill_id", "subject_skill", "job_subject_skill"),
        ("agg_category_trend", "category_id", "subject_category", "job_subject_category"),
    ):
        counts.append(_replace_table(
            con, table,
            f"""
            WITH hits AS (
                SELECT js.subject_id, t.period_type, t.period, t.segment_type, t.segment_value, count(*) AS job_count
                FROM trend_job t JOIN {job_subjects} js USING (job_id) GROUP BY ALL)
            SELECT s.subject_id || '|' || c.period || '|' || c.period_type || '|'
                     || c.segment_type || '=' || c.segment_value AS id,
                   s.subject_id AS {key}, c.period, c.period_type, c.segment_type, c.segment_value,
                   coalesce(h.job_count, 0) AS job_count, c.total_jobs,
                   round(100.0 * coalesce(h.job_count, 0) / c.total_jobs, 3) AS prevalence_pct
            FROM {subjects} s CROSS JOIN trend_cell c
            LEFT JOIN hits h ON h.subject_id = s.subject_id AND h.period_type = c.period_type
                 AND h.period = c.period AND h.segment_type = c.segment_type AND h.segment_value = c.segment_value
            ORDER BY {key}, c.period_type, c.period, c.segment_type, c.segment_value
            """,
            primary_key="id",
        ))
    return counts[0], counts[1]


# --- Counts for the graph and companies -------------------------------------------------


def build_counts(con: duckdb.DuckDBPyConnection, cfg: AggregateConfig) -> dict[str, int]:
    n: dict[str, int] = {}
    n["agg_cooccurrence"] = _replace_table(
        con, "agg_cooccurrence",
        """
        WITH jobs AS (SELECT b.year, js.job_id, js.skill_id
                      FROM agg_job_skill js JOIN agg_base b USING (job_id)),
        totals AS (SELECT year, count(*) AS total_jobs FROM agg_base WHERE has_description GROUP BY year),
        singles AS (SELECT year, skill_id, count(*) AS n FROM jobs GROUP BY ALL),
        pairs AS (
            SELECT a.year, a.skill_id AS skill_a, b.skill_id AS skill_b, count(*) AS count
            FROM jobs a JOIN jobs b ON a.job_id = b.job_id AND a.skill_id < b.skill_id
            GROUP BY ALL HAVING count(*) >= ?)
        SELECT p.year AS period, p.skill_a, p.skill_b, p.count, sa.n AS n_a, sb.n AS n_b, t.total_jobs,
               p.count * t.total_jobs / (sa.n * sb.n) AS lift
        FROM pairs p
        JOIN singles sa ON sa.year = p.year AND sa.skill_id = p.skill_a
        JOIN singles sb ON sb.year = p.year AND sb.skill_id = p.skill_b
        JOIN totals t ON t.year = p.year
        ORDER BY period, skill_a, skill_b
        """,
        [cfg.min_shared], primary_key="period, skill_a, skill_b",
    )
    n["agg_company_skill"] = _replace_table(
        con, "agg_company_skill",
        """
        SELECT b.company_id, b.year AS period, js.skill_id, count(*) AS job_count
        FROM agg_job_skill js JOIN agg_base b USING (job_id)
        GROUP BY ALL HAVING count(*) >= ? ORDER BY ALL
        """,
        [cfg.min_uses], primary_key="company_id, period, skill_id",
    )
    n["agg_role_skill"] = _replace_table(
        con, "agg_role_skill",
        """
        SELECT b.role_family, b.year AS period, b.seniority, js.skill_id, count(*) AS job_count
        FROM agg_job_skill js JOIN agg_base b USING (job_id)
        GROUP BY ALL ORDER BY ALL
        """,
        primary_key="role_family, period, seniority, skill_id",
    )
    n["agg_company_role"] = _replace_table(
        con, "agg_company_role",
        "SELECT company_id, year AS period, role_family, count(*) AS job_count FROM agg_base GROUP BY ALL ORDER BY ALL",
        primary_key="company_id, period, role_family",
    )
    n["agg_company"] = _replace_table(
        con, "agg_company",
        """
        WITH ai AS (SELECT DISTINCT js.job_id FROM job_skill js JOIN skill_dictionary d USING (skill_id)
                    WHERE d.is_ai_skill)
        SELECT c.company_id, any_value(c.source) AS source, any_value(c.source_slug) AS source_slug,
               any_value(c.company_name) AS company_name, count(*) AS job_count,
               count(*) FILTER (WHERE c.has_description AND ai.job_id IS NOT NULL) AS ai_job_count
        FROM clean_job c LEFT JOIN ai USING (job_id)
        WHERE c.duplicate_of IS NULL
        GROUP BY c.company_id ORDER BY c.company_id
        """,
        primary_key="company_id",
    )
    return n


# --- Graph files -----------------------------------------------------------------------


GRAPH_VERTICES_SQL = """
SELECT * FROM (
    SELECT DISTINCT r.company_id AS id, 'Company' AS label, c.company_name AS name, CAST(NULL AS BOOLEAN) AS is_ai_skill
    FROM agg_company_role r JOIN agg_company c USING (company_id)
    UNION ALL SELECT 'role:' || role_family, 'Role', role_family, NULL FROM graph_roles
    UNION ALL SELECT 'skill:' || skill_id, 'Skill', skill_name, is_ai_skill FROM skill_dictionary
    UNION ALL SELECT 'cat:' || category_id, 'SkillCategory', category_name, NULL FROM skill_category
) ORDER BY label, id
"""

GRAPH_EDGES_SQL = """
SELECT * FROM (
    SELECT 'HIRES_FOR' AS label, company_id AS out_id, 'role:' || role_family AS in_id, period,
           CAST(NULL AS VARCHAR) AS seniority, job_count, CAST(NULL AS BIGINT) AS "count", CAST(NULL AS DOUBLE) AS lift
    FROM agg_company_role
    UNION ALL SELECT 'USES', company_id, 'skill:' || skill_id, period, NULL, job_count, NULL, NULL FROM agg_company_skill
    UNION ALL SELECT 'REQUIRES', 'role:' || role_family, 'skill:' || skill_id, period, seniority, job_count, NULL, NULL
    FROM agg_role_skill
    UNION ALL SELECT 'BELONGS_TO', 'skill:' || skill_id, 'cat:' || category_id, NULL, NULL, NULL, NULL, NULL
    FROM skill_dictionary
    UNION ALL SELECT 'CO_OCCURS_WITH', 'skill:' || skill_a, 'skill:' || skill_b, period, NULL, NULL, "count", lift
    FROM agg_cooccurrence
) ORDER BY label, period NULLS FIRST, out_id, in_id, seniority NULLS FIRST
"""


def _copy_parquet(con: duckdb.DuckDBPyConnection, select: str, path: Path) -> int:
    """Write a query to Parquet through a temporary file, so readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    con.execute(f"COPY ({select}) TO '{tmp.as_posix()}' (FORMAT parquet)")
    os.replace(tmp, path)
    return con.execute(f"SELECT count(*) FROM read_parquet('{path.as_posix()}')").fetchone()[0]


def write_graph_files(con: duckdb.DuckDBPyConnection, cfg: AggregateConfig, exchange_dir: Path) -> tuple[int, int]:
    con.execute("CREATE OR REPLACE TEMP TABLE graph_roles (role_family VARCHAR)")
    con.executemany("INSERT INTO graph_roles VALUES (?)", [[r] for r in cfg.role_families])
    con.execute(f"CREATE OR REPLACE TEMP TABLE graph_vertices AS {GRAPH_VERTICES_SQL}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE graph_edges AS {GRAPH_EDGES_SQL}")
    if not check_graph(con):
        raise SystemExit("graph checks failed; graph files not written")
    nv = _copy_parquet(con, "SELECT * FROM graph_vertices", exchange_dir / "graph_vertices.parquet")
    ne = _copy_parquet(con, "SELECT * FROM graph_edges", exchange_dir / "graph_edges.parquet")
    return nv, ne


# --- Checks ----------------------------------------------------------------------------


def _fail(con: duckdb.DuckDBPyConnection, name: str, query: str, params: list[Any] | None = None) -> bool:
    """Log an error and return False when `query` returns a non-zero count."""
    bad = con.execute(query, params or []).fetchone()[0]
    if bad:
        logger.error("Check failed: %s (%d)", name, bad)
    return not bad


def check_graph(con: duckdb.DuckDBPyConnection) -> bool:
    ok = _fail(con, "duplicate vertex ids", "SELECT count(*) - count(DISTINCT id) FROM graph_vertices")
    ok &= _fail(con, "edge endpoints missing from vertices",
                "SELECT count(*) FROM graph_edges e WHERE e.out_id NOT IN (SELECT id FROM graph_vertices) "
                "OR e.in_id NOT IN (SELECT id FROM graph_vertices)")
    ok &= _fail(con, "duplicate edge keys",
                "SELECT count(*) FROM (SELECT 1 FROM graph_edges GROUP BY label, out_id, in_id, period, seniority "
                "HAVING count(*) > 1)")
    ok &= _fail(con, "CO_OCCURS_WITH not stored once (out_id < in_id)",
                "SELECT count(*) FROM graph_edges WHERE label = 'CO_OCCURS_WITH' AND out_id >= in_id")
    ok &= _fail(con, "period not YYYY (all but BELONGS_TO)",
                "SELECT count(*) FROM graph_edges WHERE (label = 'BELONGS_TO') = (period IS NOT NULL) "
                "OR (period IS NOT NULL AND NOT regexp_full_match(period, '\\d{4}'))")
    return ok


def check_aggregates(con: duckdb.DuckDBPyConnection, cfg: AggregateConfig) -> bool:
    values = ", ".join(f"'{v}'" for v in SENIORITY_VALUES)
    ok = _fail(con, "job_seniority rows != clean_job rows",
               "SELECT abs((SELECT count(*) FROM job_seniority) - (SELECT count(*) FROM clean_job))")
    ok &= _fail(con, "unexpected seniority", f"SELECT count(*) FROM job_seniority WHERE seniority NOT IN ({values})")
    ok &= _fail(con, "min_years_experience without an LLM level",
                "SELECT count(*) FROM job_seniority WHERE min_years_experience IS NOT NULL AND seniority_source <> 'llm'")
    for table in ("agg_skill_trend", "agg_category_trend"):
        ok &= _fail(con, f"{table}: prevalence out of 0-100 or job_count > total_jobs",
                    f"SELECT count(*) FROM {table} WHERE prevalence_pct NOT BETWEEN 0 AND 100 OR job_count > total_jobs")
        ok &= _fail(con, f"{table}: cell under the denominator threshold",
                    f"SELECT count(*) FROM {table} WHERE total_jobs < ?", [cfg.min_denominator])
        ok &= _fail(con, f"{table}: unexpected period / segment values",
                    f"""SELECT count(*) FROM {table} WHERE NOT (
                          (period_type = 'month' AND regexp_full_match(period, '\\d{{4}}-(0[1-9]|1[0-2])'))
                          OR (period_type = 'year' AND regexp_full_match(period, '\\d{{4}}')))
                        OR segment_type NOT IN ('all', 'role_family', 'seniority')
                        OR (segment_type = 'all' AND segment_value <> 'all')
                        OR (segment_type = 'seniority' AND segment_value NOT IN ({values}))""")
    ok &= _fail(con, "co-occurrence pair under the shared-posting threshold",
                "SELECT count(*) FROM agg_cooccurrence WHERE count < ?", [cfg.min_shared])
    return ok


# --- Report ----------------------------------------------------------------------------


def aggregate_report(con: duckdb.DuckDBPyConnection) -> str:
    seniority = con.execute(
        """
        SELECT s.seniority_source, s.seniority, count(*) AS postings
        FROM job_seniority s JOIN clean_job c USING (job_id) WHERE c.duplicate_of IS NULL
        GROUP BY ALL ORDER BY ALL
        """
    ).df()
    cells = con.execute(
        """
        SELECT period_type, period, max(total_jobs) FILTER (WHERE segment_type = 'all') AS total_jobs,
               count(DISTINCT segment_type || segment_value) AS segments
        FROM agg_category_trend GROUP BY ALL ORDER BY period_type DESC, period
        """
    ).df()
    pairs = con.execute(
        "SELECT period, count(*) AS pairs, round(median(lift), 2) AS median_lift FROM agg_cooccurrence GROUP BY 1 ORDER BY 1"
    ).df()
    return (
        f"Seniority (duplicate_of NULL):\n{seniority.to_string(index=False)}\n\n"
        f"Trend cells (headline sources, with description):\n{cells.to_string(index=False)}\n\n"
        f"Co-occurrence pairs:\n{pairs.to_string(index=False)}"
    )


# --- CLI -------------------------------------------------------------------------------


def run_aggregate(con: duckdb.DuckDBPyConnection, cfg: AggregateConfig, exchange_dir: Path) -> None:
    logger.info("Years %d-%d, month series %s to %s (first-seen cutoff %s), headline sources %s",
                cfg.first_year, cfg.last_year, cfg.month_start, cfg.last_month, cfg.cutoff,
                ", ".join(cfg.headline_sources))
    con.execute("BEGIN TRANSACTION")
    try:
        logger.info("job_seniority: %d rows", build_job_seniority(con, exchange_dir / "llm_seniority.parquet"))
        logger.info("Population: %d postings (duplicate_of NULL, years in range)", build_base(con, cfg))
        skill_n, cat_n = build_trends(con, cfg)
        logger.info("agg_skill_trend: %d rows, agg_category_trend: %d rows", skill_n, cat_n)
        for table, rows in build_counts(con, cfg).items():
            logger.info("%s: %d rows", table, rows)
        if not check_aggregates(con, cfg):
            raise SystemExit("aggregate checks failed; see the log above")
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    nv, ne = write_graph_files(con, cfg, exchange_dir)
    logger.info("Graph files: %d vertices, %d edges", nv, ne)
    logger.info("Edges by label:\n%s", con.execute(
        "SELECT label, count(*) AS edges FROM graph_edges GROUP BY 1 ORDER BY 1").df().to_string(index=False))
    logger.info("\n%s", aggregate_report(con))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    parse_args()
    settings = load_settings()
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])))
    try:
        cfg = AggregateConfig.from_settings(settings, latest_snapshot_date(con))
        run_aggregate(con, cfg, project_path(settings["paths"]["exchange_dir"]))
    finally:
        con.close()


if __name__ == "__main__":
    main()
