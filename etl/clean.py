"""S3 clean: readable text and derived fields for every posting in `stg_job`.

Rules (docs/design.md sections 4 and 6):
- `description_text`: `description_html` turned into plain text. Greenhouse stores its HTML
  entity-escaped (`&lt;p&gt;`) and Workday double-escapes some entities (`&amp;#xa;`), so the
  HTML is unescaped first when it holds no tags, and the text is unescaped until it stops
  changing. Block elements become line breaks, list items start with "- ", whitespace is
  collapsed and Unicode is NFKC-normalized. NULL when the posting has no description or the
  text is shorter than `clean.min_description_chars` (placeholders such as "TBD" or
  "Description here"); those postings count as having no description.
- Test postings (`clean.test_posting` patterns on the title or the start of the text, e.g.
  "TEST REQ - DO NOT APPLY", "***DEMO JOB POST***") are left out of `clean_job` and listed in
  `clean_excluded` with the pattern that matched.
- Ambiguous titles checked against the description (`clean.description_checks`): e.g. a
  "Mobile Engineer" whose description is about building maintenance (HVAC, work orders) and
  not about mobile apps is left out and listed in `clean_excluded`.
- `title` and `department`: entities decoded, whitespace collapsed.
- `company_name`: readable `source_slug` (for Workday the tenant, the part before the first
  "/"), unless `clean.company_name_overrides` in config/settings.yaml names the company.
- `posted_month`: YYYY-MM of `posted_date`, else of `first_seen_date`.
- `dedup_key`: hash of the normalized company name, title and locations. Postings with the same
  key under different `company_id`s (another source, another Workday site of the same company,
  or a slug that differs only in case) are the same jobs listed twice. Postings of one
  `company_id` are separate openings and are all kept, so in each key the `company_id` with the
  most postings is kept (ties: has a description, seen first, smallest id) and the postings of
  the other `company_id`s get `duplicate_of` = a kept posting's `job_id`.
- Location copies: among the postings kept above, postings of one `company_id` with the same
  description and the same title after removing a trailing location (`clean.location_copies`,
  e.g. "Software Engineer, Platform - Denver, CO, USA"; a US state code must end it) are one
  job posted once per location, unless they were posted far apart: sorted by posting date, a
  posting more than `window_days` (60) after the first posting of its cluster starts a new
  cluster (a re-post is new demand). In each cluster one posting is kept (active first, then
  seen first) and the others get `duplicate_of`.
  `duplicate_reason` says which rule applied (`other_company` / `location_copy`); the log lists
  the companies with the most location copies.

Converting about 530 MB of HTML is the slow part (a few minutes), so texts are cached in
`clean_job_text` and converted again only when the posting's `description_date` changes.
`clean_job` and `clean_excluded` are rebuilt on every run. The run ends by writing
`data/exchange/cleaned_postings.parquet` (docs/data_contract.md).

Run:
    python -m etl.clean            # convert new descriptions, rebuild clean_job, export
    python -m etl.clean --rebuild  # convert every description again (after a rule change)
    python -m etl.clean --sample 5 # print a few converted descriptions per source, no writes
"""

from __future__ import annotations

import argparse
import html
import logging
import re
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

from etl.common import load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

# --- HTML to text -------------------------------------------------------------------

DROP_TAGS = ["script", "style", "meta", "head", "title", "noscript", "link"]
BLOCK_TAGS = [
    "p", "div", "section", "article", "header", "footer", "blockquote", "pre", "table", "tr",
    "ul", "ol", "li", "dl", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "body",
]
INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))
SPACES_RE = re.compile(r"[^\S\n]+")
MAX_UNESCAPE_PASSES = 3


def unescape_fully(text: str) -> str:
    """Decode HTML entities until the text stops changing (double-escaped values)."""
    for _ in range(MAX_UNESCAPE_PASSES):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def normalize_inline(text: str | None) -> str | None:
    """Entities decoded, NFKC, invisible characters removed, whitespace collapsed."""
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", unescape_fully(text)).translate(INVISIBLE)
    return " ".join(text.split()) or None


TAG_RE = re.compile(r"</?(p|div|li|ul|ol|br|span|strong|b|em|h[1-6])\b[^>]*>", re.IGNORECASE)


def html_to_text(raw: str | None) -> str | None:
    """Plain text of one `description_html` value; None when nothing readable is left.

    Some Workday descriptions mix real tags with entity-escaped ones (`&lt;br&gt;`); those
    only become tags after unescaping, so a result that still holds tags is parsed again.
    """
    text = _html_to_text_once(raw)
    if text is not None and TAG_RE.search(text):
        text = _html_to_text_once(text)
    return text


def _html_to_text_once(raw: str | None) -> str | None:
    if raw is None:
        return None
    markup = raw
    if "<" not in markup and "&lt;" in markup:
        markup = html.unescape(markup)  # Greenhouse: the whole document is entity-escaped
    soup = BeautifulSoup(markup, "html.parser")
    for tag in soup(DROP_TAGS):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for li in soup.find_all("li"):
        li.insert(0, "- ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    text = unicodedata.normalize("NFKC", unescape_fully(soup.get_text())).translate(INVISIBLE)
    lines = (SPACES_RE.sub(" ", line).strip() for line in text.split("\n"))
    kept = [line for line in lines if line and line != "-"]
    return "\n".join(kept) or None


def _convert_batch(rows: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    return [(job_id, html_to_text(raw)) for job_id, raw in rows]


# --- Company names ------------------------------------------------------------------

DOMAIN_SUFFIX_RE = re.compile(r"[.\-_](com|org|net|io|ai|co|us|careers|jobs)$", re.IGNORECASE)
# Board numbers such as `collabera2` or `callibrity-solutions-1`; only after three letters, so
# short names such as `s2` or `x9` keep their digit.
TRAILING_DIGITS_RE = re.compile(r"(?<=[a-z]{3})[-_]?\d+$")
# A one-word name of up to three characters is an abbreviation: `pnc` -> `PNC`, `1x` -> `1X`.
ABBREVIATION_MAX_CHARS = 3


def company_key(source: str, source_slug: str) -> str:
    """`source:tenant`; the tenant is the slug up to the first "/" (Workday site paths)."""
    return f"{source}:{source_slug.split('/')[0]}"


def readable_company(source: str, source_slug: str, overrides: dict[str, str]) -> str:
    """Display name for a company from its slug, e.g. `praia-health` -> `Praia Health`."""
    key = company_key(source, source_slug)
    if key in overrides:
        return overrides[key]
    base = source_slug.split("/")[0].strip()
    if base != base.lower() or " " in base:
        return base  # already written by the company (Ashby), e.g. "Applied Compute"
    base = TRAILING_DIGITS_RE.sub("", DOMAIN_SUFFIX_RE.sub("", base))
    words = [w for w in re.split(r"[-_.\s]+", base) if w]
    if len(words) == 1 and len(words[0]) <= ABBREVIATION_MAX_CHARS:
        return words[0].upper()
    return " ".join(w.capitalize() for w in words) or source_slug


# --- Tables -------------------------------------------------------------------------


def sync_text_cache(con: duckdb.DuckDBPyConnection, rebuild: bool, workers: int, batch_size: int) -> None:
    """Convert descriptions that are new or changed since the last run into `clean_job_text`."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS clean_job_text "
        "(job_id VARCHAR PRIMARY KEY, description_date DATE, description_text VARCHAR)"
    )
    if rebuild:
        con.execute("DELETE FROM clean_job_text")
    removed = con.execute(
        "DELETE FROM clean_job_text WHERE job_id NOT IN "
        "(SELECT job_id FROM stg_job_description WHERE description_html IS NOT NULL)"
    ).fetchall()[0][0]
    pending = con.execute(
        """
        SELECT d.job_id FROM stg_job_description d
        LEFT JOIN clean_job_text c USING (job_id)
        WHERE d.description_html IS NOT NULL
          AND (c.job_id IS NULL OR c.description_date IS DISTINCT FROM d.description_date)
        ORDER BY d.job_id
        """
    ).fetchall()
    ids = [r[0] for r in pending]
    logger.info("clean_job_text: %d descriptions to convert, %d removed", len(ids), removed)
    if not ids:
        return
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool, tqdm(total=len(ids), unit="posting") as bar:
        for offset in range(0, len(ids), batch_size):
            chunk = ids[offset:offset + batch_size]
            rows = con.execute(
                "SELECT job_id, description_html FROM stg_job_description "
                "WHERE job_id IN (SELECT unnest(?))",
                [chunk],
            ).fetchall()
            step = max(1, len(rows) // (workers * 4))
            parts = [rows[i:i + step] for i in range(0, len(rows), step)]
            converted = [pair for part in pool.map(_convert_batch, parts) for pair in part]
            frame = pd.DataFrame(converted, columns=["job_id", "description_text"])
            con.register("converted", frame)
            try:
                # One transaction per batch: an interrupted run keeps the finished batches.
                con.execute("BEGIN TRANSACTION")
                con.execute(
                    """
                    INSERT OR REPLACE INTO clean_job_text
                    SELECT c.job_id, d.description_date, c.description_text
                    FROM converted c JOIN stg_job_description d USING (job_id)
                    """
                )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.unregister("converted")
            bar.update(len(rows))
    logger.info("Converted %d descriptions in %.1f min", len(ids), (time.monotonic() - start) / 60)


CLEAN_JOB_QUERY = r"""
WITH RECURSIVE base AS (
    SELECT
        j.*,
        j.source || ':' || j.source_slug AS company_id,
        n.company_name,
        clean_inline(j.title) AS title_clean,
        clean_inline(j.department) AS department_clean,
        CASE WHEN strlen(t.description_text) >= getvariable('min_description_chars')
             THEN t.description_text END AS description_text,
        coalesce(strlen(t.description_text) >= getvariable('min_description_chars'), false)
            AS has_description,
        strftime(coalesce(j.posted_date, j.first_seen_date), '%Y-%m') AS posted_month
    FROM stg_job j
    JOIN company_names n ON n.company_id = j.source || ':' || j.source_slug
    LEFT JOIN clean_job_text t USING (job_id)
    WHERE j.job_id NOT IN (SELECT job_id FROM clean_excluded)
),
keyed AS (
    SELECT *,
        md5(concat_ws('|',
            regexp_replace(lower(company_name), '[^a-z0-9]+', '', 'g'),
            trim(regexp_replace(lower(title_clean), '[^a-z0-9]+', ' ', 'g')),
            array_to_string(list_sort(list_transform(locations, lambda x: lower(trim(x)))), ';')
        )) AS dedup_key
    FROM base
),
-- Within one dedup_key, postings of the same company_id are separate openings; postings of
-- other company_ids repeat them. Keep every posting of the company_id with the most
-- postings in the group (ties: has a description, seen first, smallest id).
per_company AS (
    SELECT dedup_key, company_id, count(*) AS n,
           bool_or(has_description) AS any_description,
           min(first_seen_date) AS first_seen,
           arg_min(job_id, (NOT has_description, first_seen_date, job_id)) AS best_job_id
    FROM keyed GROUP BY ALL
),
kept AS (
    SELECT dedup_key,
           arg_min(company_id, (-n, NOT any_description, first_seen, company_id)) AS kept_company_id,
           arg_min(best_job_id, (-n, NOT any_description, first_seen, company_id)) AS kept_job_id
    FROM per_company GROUP BY dedup_key
),
ranked AS (
    SELECT k.*, kept.kept_company_id, kept.kept_job_id
    FROM keyed k JOIN kept USING (dedup_key)
),
stage1 AS (
    SELECT
        job_id, company_id, company_name, source, source_slug,
        title_clean AS title, department_clean AS department,
        apply_url, employment_type, locations, location_basis, url_location, remote,
        posted_at, posted_date, posted_month, updated_at,
        salary_min, salary_max, salary_currency, salary_period,
        first_seen_date, last_seen_date, n_snapshots, is_active,
        description_text, has_description, dedup_key,
        CASE WHEN company_id <> kept_company_id THEN kept_job_id END AS duplicate_of
    FROM ranked
),
-- One job posted once per location: among the postings kept above, those of one company_id
-- with the same description and the same title after removing a trailing location are one
-- job, unless posted far apart (see `window_walk`). Keep one per cluster (active first, then seen
-- first, then smallest id); the others point to it.
copies AS (
    SELECT job_id, company_id, is_active, first_seen_date,
        coalesce(posted_date, first_seen_date) AS window_date,
        md5(concat_ws('|',
            trim(regexp_replace(lower(regexp_replace(title, getvariable('title_location_suffix'), '')),
                                '[^a-z0-9]+', ' ', 'g')),
            description_text
        )) AS copy_key
    FROM stage1
    WHERE duplicate_of IS NULL AND has_description
),
ordered AS (
    SELECT *, row_number() OVER (PARTITION BY company_id, copy_key ORDER BY window_date, job_id) AS rn
    FROM copies
    QUALIFY count(*) OVER (PARTITION BY company_id, copy_key) > 1
),
-- Walk each group in posting-date order: a posting more than window_days after the first
-- posting of the current cluster starts a new cluster.
window_walk AS (
    SELECT company_id, copy_key, rn, job_id, window_date AS cluster_start, 1 AS cluster
    FROM ordered WHERE rn = 1
    UNION ALL
    SELECT o.company_id, o.copy_key, o.rn, o.job_id,
        CASE WHEN o.window_date - w.cluster_start > getvariable('copy_window_days')
             THEN o.window_date ELSE w.cluster_start END,
        CASE WHEN o.window_date - w.cluster_start > getvariable('copy_window_days')
             THEN w.cluster + 1 ELSE w.cluster END
    FROM window_walk w
    JOIN ordered o ON o.company_id = w.company_id AND o.copy_key = w.copy_key AND o.rn = w.rn + 1
),
clustered AS (
    SELECT o.*, w.cluster FROM ordered o JOIN window_walk w USING (company_id, copy_key, rn)
),
copy_kept AS (
    SELECT company_id, copy_key, cluster,
           arg_min(job_id, (NOT is_active, first_seen_date, job_id)) AS kept_job_id
    FROM clustered GROUP BY ALL HAVING count(*) > 1
),
copy_of AS (
    SELECT c.job_id, k.kept_job_id
    FROM clustered c JOIN copy_kept k USING (company_id, copy_key, cluster)
    WHERE c.job_id <> k.kept_job_id
)
SELECT
    s.* EXCLUDE (duplicate_of),
    -- A posting repeated under another company_id points to the kept posting of its own
    -- company_id; when that one is itself a location copy, it points to the copy kept instead.
    CASE WHEN s.duplicate_of IS NOT NULL THEN coalesce(t.kept_job_id, s.duplicate_of)
         ELSE c.kept_job_id END AS duplicate_of,
    CASE WHEN s.duplicate_of IS NOT NULL THEN 'other_company'
         WHEN c.kept_job_id IS NOT NULL THEN 'location_copy' END AS duplicate_reason
FROM stage1 s
LEFT JOIN copy_of c ON c.job_id = s.job_id
LEFT JOIN copy_of t ON t.job_id = s.duplicate_of
ORDER BY s.job_id
"""


def find_test_postings(con: duckdb.DuckDBPyConnection, rules: dict[str, list[str]]) -> pd.DataFrame:
    """Postings whose title or start of text matches a test-posting pattern, with the reason."""
    title_res = [re.compile(p, re.IGNORECASE) for p in rules.get("title_patterns", [])]
    text_res = [re.compile(p, re.IGNORECASE) for p in rules.get("description_patterns", [])]
    rows = con.execute(
        "SELECT j.job_id, j.title, left(t.description_text, 300) FROM stg_job j "
        "LEFT JOIN clean_job_text t USING (job_id) ORDER BY j.job_id"
    ).fetchall()
    found = []
    for job_id, title, text in rows:
        title = normalize_inline(title) or ""
        reason = next((f"title: {r.pattern}" for r in title_res if r.search(title)), None)
        if reason is None and text:
            reason = next((f"description: {r.pattern}" for r in text_res if r.search(text.strip())), None)
        if reason:
            found.append((job_id, reason))
    return pd.DataFrame(found, columns=["job_id", "reason"])


def find_by_description(con: duckdb.DuckDBPyConnection, checks: list[dict]) -> pd.DataFrame:
    """Postings whose title is ambiguous and whose description shows they are not SWE.

    Each check (`clean.description_checks`) names a `title` pattern; a matching posting is
    left out when its description matches `exclude_if` and not `unless`. Postings without a
    description stay (the title alone cannot tell).
    """
    found: list[tuple[str, str]] = []
    if not checks:
        return pd.DataFrame(found, columns=["job_id", "reason"])
    rows = con.execute(
        "SELECT j.job_id, j.title, t.description_text FROM stg_job j "
        "JOIN clean_job_text t USING (job_id) WHERE t.description_text IS NOT NULL ORDER BY j.job_id"
    ).fetchall()
    for check in checks:
        title_re = re.compile(check["title"], re.IGNORECASE)
        exclude_re = re.compile(check["exclude_if"], re.IGNORECASE)
        unless_re = re.compile(check["unless"], re.IGNORECASE)
        for job_id, title, text in rows:
            if title_re.search(normalize_inline(title) or "") and exclude_re.search(text) and not unless_re.search(text):
                found.append((job_id, f"description check: {check['name']}"))
    return pd.DataFrame(found, columns=["job_id", "reason"])


def title_location_suffix(copies_cfg: dict, state_codes: list[str]) -> str:
    """The RE2 pattern of a trailing location in a title, with the real US state codes filled in."""
    codes = "|".join(list(state_codes) + list(copies_cfg.get("extra_state_codes") or []))
    return copies_cfg["title_location_suffix"].replace("{state_codes}", codes)


def build_clean_job(con: duckdb.DuckDBPyConnection, cfg: dict, state_codes: list[str]) -> int:
    """Rebuild `clean_excluded` and `clean_job` from `stg_job` and the text cache in one transaction.

    `state_codes` are the US state codes of `filters.us_location` (used by the location-copy rule).
    """
    overrides = cfg.get("company_name_overrides") or {}
    tests = find_test_postings(con, cfg.get("test_posting") or {})
    by_description = find_by_description(con, cfg.get("description_checks") or [])
    by_description = by_description[~by_description["job_id"].isin(tests["job_id"])]
    excluded = pd.concat([tests, by_description], ignore_index=True)
    con.execute(f"SET VARIABLE min_description_chars = {int(cfg['min_description_chars'])}")
    suffix = title_location_suffix(cfg["location_copies"], state_codes).replace("'", "''")
    con.execute(f"SET VARIABLE title_location_suffix = '{suffix}'")
    con.execute(f"SET VARIABLE copy_window_days = {int(cfg['location_copies']['window_days'])}")
    con.register("excluded_postings", excluded)
    companies = con.execute("SELECT DISTINCT source, source_slug FROM stg_job").fetchall()
    names = pd.DataFrame(
        [(f"{s}:{slug}", readable_company(s, slug, overrides)) for s, slug in companies],
        columns=["company_id", "company_name"],
    )
    con.register("company_names", names)
    try:
        con.execute("BEGIN TRANSACTION")
        con.execute("CREATE OR REPLACE TABLE clean_excluded AS SELECT * FROM excluded_postings ORDER BY job_id")
        con.execute(f"CREATE OR REPLACE TABLE clean_job AS {CLEAN_JOB_QUERY}")
        con.execute("ALTER TABLE clean_job ADD PRIMARY KEY (job_id)")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("company_names")
        con.unregister("excluded_postings")
    rows = con.execute("SELECT count(*) FROM clean_job").fetchall()[0][0]
    logger.info(
        "Rebuilt clean_job: %d postings (left out: %d test postings, %d by description checks)",
        rows, len(tests), len(by_description),
    )
    return rows


def export_cleaned_postings(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    """Write the exchange file for AI services (every posting; '' when no description)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    con.execute(
        f"""
        COPY (
            SELECT job_id, title, company_name, department,
                   coalesce(description_text, '') AS description_text
            FROM clean_job ORDER BY job_id
        ) TO '{tmp.as_posix()}' (FORMAT parquet)
        """
    )
    tmp.replace(path)  # consumers never see a half-written file
    rows = con.execute(f"SELECT count(*) FROM '{path.as_posix()}'").fetchall()[0][0]
    logger.info("Wrote %s: %d postings", path, rows)
    return rows


# --- Checks and report --------------------------------------------------------------


def check_clean_job(con: duckdb.DuckDBPyConnection) -> bool:
    checks = {
        "every stg_job posting is in clean_job or clean_excluded": (
            "SELECT (SELECT count(*) FROM clean_job) + (SELECT count(*) FROM clean_excluded) = (SELECT count(*) FROM stg_job)"
        ),
        "every description was converted": """
            SELECT count(*) = 0 FROM stg_job_description d JOIN clean_job c USING (job_id)
            WHERE d.description_html IS NOT NULL AND c.description_text IS NULL
              AND d.job_id NOT IN (SELECT job_id FROM clean_job_text)""",
        "no HTML tags left in description_text": (
            "SELECT count(*) = 0 FROM clean_job WHERE regexp_matches(description_text, '</?(p|div|li|ul|ol|br|span|strong)\\b[^>]*>')"
        ),
        "no entities left in title or description_text": (
            "SELECT count(*) = 0 FROM clean_job WHERE regexp_matches(coalesce(title, '') || coalesce(description_text, ''), "
            "'&(amp|lt|gt|quot|nbsp|#x?[0-9a-f]+);')"
        ),
        "every posting has a title, company_name and posted_month": (
            "SELECT count(*) = 0 FROM clean_job WHERE title IS NULL OR company_name IS NULL OR posted_month IS NULL"
        ),
        "duplicate_reason is set exactly when duplicate_of is": (
            "SELECT count(*) = 0 FROM clean_job WHERE (duplicate_of IS NULL) <> (duplicate_reason IS NULL)"
        ),
        "duplicate_of points to a kept posting": """
            SELECT count(*) = 0 FROM clean_job a LEFT JOIN clean_job b ON a.duplicate_of = b.job_id
            WHERE a.duplicate_of IS NOT NULL AND (b.job_id IS NULL OR b.duplicate_of IS NOT NULL)""",
    }
    ok = True
    for name, query in checks.items():
        passed = bool(con.execute(query).fetchall()[0][0])
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: %s", "passed" if passed else "FAILED", name)
    return ok


def clean_report(con: duckdb.DuckDBPyConnection) -> str:
    df = con.execute(
        """
        SELECT source, count(*) AS postings,
               count(*) FILTER (WHERE has_description) AS with_description,
               round(median(strlen(description_text))) AS median_chars,
               max(strlen(description_text)) AS max_chars,
               count(*) FILTER (WHERE duplicate_reason = 'other_company') AS dup_other_company,
               count(*) FILTER (WHERE duplicate_reason = 'location_copy') AS dup_location_copy
        FROM clean_job GROUP BY ROLLUP (source) ORDER BY source NULLS LAST
        """
    ).df()
    df["source"] = df["source"].fillna("total")
    return df.to_string(index=False)


def location_copy_report(con: duckdb.DuckDBPyConnection, top: int) -> str:
    """Companies with the most location copies, to check for real multiple openings."""
    df = con.execute(
        """
        WITH c AS (
            SELECT d.company_name, d.duplicate_of, k.title AS kept_title
            FROM clean_job d JOIN clean_job k ON k.job_id = d.duplicate_of
            WHERE d.duplicate_reason = 'location_copy')
        SELECT company_name, count(DISTINCT duplicate_of) AS jobs, count(*) + count(DISTINCT duplicate_of) AS postings,
               count(*) AS marked, any_value(kept_title) AS example_title
        FROM c GROUP BY company_name ORDER BY marked DESC, company_name LIMIT ?
        """,
        [top],
    ).df()
    totals = con.execute(
        """
        SELECT count(*) AS marked, count(DISTINCT duplicate_of) AS jobs, count(DISTINCT company_id) AS companies
        FROM clean_job WHERE duplicate_reason = 'location_copy'
        """
    ).fetchone()
    return (f"Location copies: {totals[0]} postings marked, copies of {totals[1]} jobs at {totals[2]} companies; "
            f"top {top} companies (postings = jobs + marked copies):\n{df.to_string(index=False)}")


def print_samples(con: duckdb.DuckDBPyConnection, per_source: int, chars: int = 700) -> None:
    rows = con.execute(
        """
        SELECT j.source, d.job_id, d.description_html FROM stg_job_description d
        JOIN stg_job j USING (job_id) WHERE d.description_html IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY j.source ORDER BY hash(d.job_id)) <= ?
        ORDER BY j.source
        """,
        [per_source],
    ).fetchall()
    for source, job_id, raw in rows:
        text = html_to_text(raw) or ""
        print(f"===== {source} {job_id} ({len(raw)} -> {len(text)} chars)\n{text[:chars]}\n")


# --- CLI ----------------------------------------------------------------------------


def run_clean(rebuild: bool) -> None:
    settings = load_settings()
    cfg = settings["clean"]
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])))
    con.create_function("clean_inline", normalize_inline, ["VARCHAR"], "VARCHAR", null_handling="special")
    sync_text_cache(con, rebuild, cfg["workers"], cfg["batch_size"])
    build_clean_job(con, cfg, settings["filters"]["us_location"]["state_codes"])
    ok = check_clean_job(con)
    logger.info("clean_job by source:\n%s", clean_report(con))
    logger.info("%s", location_copy_report(con, int(cfg["location_copies"]["report_companies"])))
    export_cleaned_postings(con, project_path(settings["paths"]["exchange_dir"]) / "cleaned_postings.parquet")
    con.close()
    if not ok:
        raise SystemExit("clean_job checks failed; see the log above")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="convert every description again")
    parser.add_argument("--sample", type=int, metavar="N", help="print N converted descriptions per source and exit")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.sample:
        settings = load_settings()
        con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])), read_only=True)
        print_samples(con, args.sample)
        con.close()
        return
    run_clean(args.rebuild)


if __name__ == "__main__":
    main()
