"""S4 classify: role family, title seniority and skills for every posting in `clean_job`.

Rules (docs/design.md section 6; role and seniority patterns in `classify` in
config/settings.yaml, skills in config/skill_taxonomy.yaml):
- `role_family`: from the title, the first matching family in the order ML/AI, Data,
  DevOps/SRE/Platform, Mobile, Full-stack, Frontend, Backend; otherwise General SWE.
- `title_seniority`: from the title. Spans such as "Member of Technical Staff" are removed
  first, then a company's own ladder (`company_levels`, e.g. Netflix "Engineer 5" is Senior), then
  the levels Intern, Staff+, Senior, Mid, Entry in that order; the first match wins. NULL when no
  rule matches: postings with a description then go to the LLM
  step (`data/exchange/needs_llm_seniority.parquet`), the others stay Unknown.
- Skills: a posting has a skill when one of the skill's patterns matches its title plus
  `description_text` (the title only when there is no description), after the skill's
  `exclude` spans are replaced by a space. Patterns are RE2 and run in DuckDB. Postings of the
  skill's `exclude_companies` (the employer's own product or a company of the same name) never
  get it.

Writes the DuckDB tables `classify_job` (PK `job_id`: `role_family`, `title_seniority`),
`skill_category`, `skill_dictionary` and `job_skill` (PK `job_id` + `skill_id`), and the
exchange file `needs_llm_seniority.parquet` (docs/data_contract.md). Matching all skills takes
a few minutes.

Run:
    python -m etl.classify              # roles, seniority and skills
    python -m etl.classify --no-skills  # roles and seniority only (seconds)
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from etl.common import load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

SENIORITY_LEVELS = ("Intern", "Entry", "Mid", "Senior", "Staff+")
ID_RE = re.compile(r"[a-z][a-z0-9_]*")
CATEGORY_KEYS = {"id", "name", "is_ai"}
SKILL_KEYS = {"id", "name", "category", "patterns", "case_sensitive", "exclude", "exclude_companies"}


@dataclass(frozen=True)
class TitleRules:
    """Compiled role family and seniority rules from `classify` in config/settings.yaml."""

    families: list[tuple[str, re.Pattern[str]]]
    default_family: str
    strip: list[re.Pattern[str]]
    levels: list[tuple[str, list[re.Pattern[str]]]]
    # company_id -> its own ladder, checked before `levels`; a level None means "no level".
    company_levels: dict[str, list[tuple[str | None, list[re.Pattern[str]]]]]

    @classmethod
    def from_settings(cls, cfg: dict) -> TitleRules:
        sen = cfg["seniority"]

        def compile_levels(raw: list[dict], allow_none: bool) -> list[tuple[str | None, list[re.Pattern[str]]]]:
            levels = [(lvl["name"], [re.compile(p, re.I) for p in lvl["patterns"]]) for lvl in raw]
            unknown = {name for name, _ in levels} - set(SENIORITY_LEVELS) - ({None} if allow_none else set())
            if unknown:
                raise ValueError(f"Unknown seniority levels in settings: {sorted(map(str, unknown))}")
            return levels

        company_levels = {}
        for ladder in sen.get("company_levels", []):
            for company_id in ladder["companies"]:
                company_levels[company_id] = compile_levels(ladder["levels"], allow_none=True)
        return cls(
            families=[(f["name"], re.compile(f["pattern"], re.I)) for f in cfg["role_family"]],
            default_family=cfg["default_role_family"],
            strip=[re.compile(p, re.I) for p in sen.get("strip", [])],
            levels=compile_levels(sen["levels"], allow_none=False),
            company_levels=company_levels,
        )

    def role_family(self, title: str | None) -> str:
        title = title or ""
        for name, pattern in self.families:
            if pattern.search(title):
                return name
        return self.default_family

    def seniority(self, title: str | None, company_id: str | None = None) -> str | None:
        text = title or ""
        for pattern in self.strip:
            text = pattern.sub(" ", text)
        for name, patterns in self.company_levels.get(company_id or "", []):
            if any(p.search(text) for p in patterns):
                return name
        for name, patterns in self.levels:
            if any(p.search(text) for p in patterns):
                return name
        return None


def classify_titles(titles: pd.DataFrame, rules: TitleRules) -> pd.DataFrame:
    """Return `job_id`, `role_family`, `title_seniority` for a frame with `job_id`, `title` and
    optionally `company_id` (needed for company ladders)."""
    # Many postings share a title, so each distinct title is classified once; postings of a
    # company with its own ladder are classified one by one.
    distinct = pd.Series(titles["title"].fillna("").unique())
    family = dict(zip(distinct, distinct.map(rules.role_family)))
    seniority = dict(zip(distinct, distinct.map(rules.seniority)))
    t = titles["title"].fillna("")
    level = t.map(seniority)
    if "company_id" in titles and rules.company_levels:
        own = titles["company_id"].isin(list(rules.company_levels))
        level = level.astype(object)
        level[own] = [rules.seniority(title, cid) for title, cid in zip(t[own], titles["company_id"][own])]
    return pd.DataFrame({"job_id": titles["job_id"], "role_family": t.map(family), "title_seniority": level})


def build_classify_job(con: duckdb.DuckDBPyConnection, rules: TitleRules) -> int:
    """Rebuild `classify_job` from `clean_job`."""
    titles = con.execute("SELECT job_id, title, company_id FROM clean_job ORDER BY job_id").df()
    result = classify_titles(titles, rules)
    con.register("classified", result)
    try:
        con.execute("BEGIN TRANSACTION")
        con.execute(
            "CREATE OR REPLACE TABLE classify_job AS "
            "SELECT job_id, role_family, title_seniority FROM classified ORDER BY job_id"
        )
        con.execute("ALTER TABLE classify_job ADD PRIMARY KEY (job_id)")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("classified")
    logger.info("Rebuilt classify_job: %d postings", len(result))
    return len(result)


def export_needs_llm_seniority(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    """Write postings with a description whose title gives no seniority (docs/data_contract.md)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    con.execute(
        f"""
        COPY (
            SELECT c.job_id, c.title, c.description_text
            FROM clean_job c JOIN classify_job k USING (job_id)
            WHERE c.has_description AND k.title_seniority IS NULL
            ORDER BY c.job_id
        ) TO '{tmp.as_posix()}' (FORMAT parquet)
        """
    )
    tmp.replace(path)  # consumers never see a half-written file
    rows = con.execute(f"SELECT count(*) FROM '{path.as_posix()}'").fetchall()[0][0]
    logger.info("Wrote %s: %d postings", path, rows)
    return rows


# --- Skills -------------------------------------------------------------------------


def load_taxonomy(path: Path) -> dict[str, Any]:
    """Load config/skill_taxonomy.yaml and check its structure (ids, categories, keys)."""
    with path.open(encoding="utf-8") as f:
        tax = yaml.safe_load(f)
    problems: list[str] = []
    category_ids = [c.get("id") for c in tax["categories"]]
    skill_ids = [s.get("id") for s in tax["skills"]]
    for kind, ids in (("category", category_ids), ("skill", skill_ids)):
        problems += [f"duplicate {kind} id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
        problems += [f"{kind} id {i!r} is not lower snake_case" for i in ids if not ID_RE.fullmatch(str(i))]
    for c in tax["categories"]:
        if set(c) != CATEGORY_KEYS or not isinstance(c["is_ai"], bool):
            problems.append(f"category {c.get('id')}: needs exactly {sorted(CATEGORY_KEYS)}, is_ai true/false")
    for s in tax["skills"]:
        if set(s) - SKILL_KEYS or not {"id", "name", "category", "patterns"} <= set(s):
            problems.append(f"skill {s.get('id')}: keys must be within {sorted(SKILL_KEYS)}")
        if s.get("category") not in category_ids:
            problems.append(f"skill {s.get('id')}: unknown category {s.get('category')!r}")
        if not s.get("patterns"):
            problems.append(f"skill {s.get('id')}: no patterns")
        companies = s.get("exclude_companies", [])
        if not isinstance(companies, list) or not all(isinstance(c, str) and ":" in c for c in companies):
            problems.append(f"skill {s.get('id')}: exclude_companies must be a list of company_ids")
    if problems:
        raise ValueError("Invalid skill taxonomy:\n  " + "\n  ".join(problems))
    return tax


def taxonomy_tables(tax: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`skill_category` and `skill_dictionary` rows; a skill's `is_ai_skill` is its category's `is_ai`."""
    categories = pd.DataFrame(
        [(c["id"], c["name"], c["is_ai"]) for c in tax["categories"]],
        columns=["category_id", "category_name", "is_ai"],
    )
    is_ai = dict(zip(categories["category_id"], categories["is_ai"]))
    skills = pd.DataFrame(
        [
            (s["id"], s["name"], s["category"], is_ai[s["category"]], list(s["patterns"]),
             bool(s.get("case_sensitive", False)), list(s.get("exclude", [])), list(s.get("exclude_companies", [])))
            for s in tax["skills"]
        ],
        columns=["skill_id", "skill_name", "category_id", "is_ai_skill", "patterns", "case_sensitive", "exclude",
                 "exclude_companies"],
    )
    return categories, skills


def _flagged(pattern: str, case_sensitive: bool) -> str:
    return pattern if case_sensitive else f"(?i){pattern}"


def skill_match_select(skills: list[dict[str, Any]]) -> tuple[str, dict[str, str]]:
    """SELECT list with one boolean column per skill over a `text` column, and its parameters."""
    columns, params = [], {}
    for i, skill in enumerate(skills):
        cs = bool(skill.get("case_sensitive", False))
        text = "text"
        # A removed span becomes a space, so the text on either side cannot join into a match.
        for j, pattern in enumerate(skill.get("exclude", [])):
            params[f"e{i}_{j}"] = _flagged(pattern, cs)
            text = f"regexp_replace({text}, $e{i}_{j}, ' ', 'g')"
        params[f"p{i}"] = _flagged("|".join(f"(?:{p})" for p in skill["patterns"]), cs)
        columns.append(f'regexp_matches({text}, $p{i}) AS "{skill["id"]}"')
    return ", ".join(columns), params


def match_skills(con: duckdb.DuckDBPyConnection, texts_query: str, skills: list[dict[str, Any]]) -> pd.DataFrame:
    """Return (`job_id`, `skill_id`) for every skill matching a query that yields `job_id`, `text`."""
    select, params = skill_match_select(skills)
    con.execute(f"CREATE OR REPLACE TEMP TABLE skill_hits AS SELECT job_id, {select} FROM ({texts_query})", params)
    hits = con.execute(
        """
        SELECT job_id, skill_id FROM (
            UNPIVOT skill_hits ON COLUMNS(* EXCLUDE (job_id)) INTO NAME skill_id VALUE hit
        ) WHERE hit ORDER BY job_id, skill_id
        """
    ).df()
    con.execute("DROP TABLE skill_hits")
    return hits


JOB_TEXT_QUERY = """
    SELECT job_id, title || chr(10) || coalesce(description_text, '') AS text FROM clean_job
"""


def drop_excluded_companies(con: duckdb.DuckDBPyConnection, hits: pd.DataFrame, skills: list[dict[str, Any]]) -> pd.DataFrame:
    """Remove (`job_id`, `skill_id`) pairs whose posting belongs to one of the skill's `exclude_companies`."""
    excluded = pd.DataFrame(
        [(s["id"], c) for s in skills for c in s.get("exclude_companies", [])], columns=["skill_id", "company_id"]
    )
    if excluded.empty:
        return hits
    con.register("hits_in", hits)
    con.register("excluded_in", excluded)
    try:
        kept = con.execute(
            """
            SELECT h.job_id, h.skill_id FROM hits_in h JOIN clean_job c USING (job_id)
            ANTI JOIN excluded_in e ON e.skill_id = h.skill_id AND e.company_id = c.company_id
            ORDER BY h.job_id, h.skill_id
            """
        ).df()
    finally:
        con.unregister("hits_in")
        con.unregister("excluded_in")
    logger.info("Dropped %d posting-skill pairs of the skills' exclude_companies", len(hits) - len(kept))
    return kept


def build_skill_tables(con: duckdb.DuckDBPyConnection, tax: dict[str, Any]) -> int:
    """Rebuild `skill_category`, `skill_dictionary` and `job_skill` from the taxonomy and `clean_job`."""
    categories, skills = taxonomy_tables(tax)
    start = time.monotonic()
    hits = match_skills(con, JOB_TEXT_QUERY, tax["skills"])
    logger.info("Matched %d skills in %.0f s: %d posting-skill pairs", len(skills), time.monotonic() - start, len(hits))
    hits = drop_excluded_companies(con, hits, tax["skills"])
    for name, frame in (("categories_df", categories), ("skills_df", skills), ("hits_df", hits)):
        con.register(name, frame)
    try:
        con.execute("BEGIN TRANSACTION")
        con.execute("CREATE OR REPLACE TABLE skill_category AS SELECT * FROM categories_df")
        con.execute("ALTER TABLE skill_category ADD PRIMARY KEY (category_id)")
        con.execute("CREATE OR REPLACE TABLE skill_dictionary AS SELECT * FROM skills_df")
        con.execute("ALTER TABLE skill_dictionary ADD PRIMARY KEY (skill_id)")
        con.execute("CREATE OR REPLACE TABLE job_skill AS SELECT job_id, skill_id FROM hits_df ORDER BY job_id, skill_id")
        con.execute("ALTER TABLE job_skill ADD PRIMARY KEY (job_id, skill_id)")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        for name in ("categories_df", "skills_df", "hits_df"):
            con.unregister(name)
    return len(hits)


# --- Checks and report --------------------------------------------------------------


def check_classify_job(con: duckdb.DuckDBPyConnection) -> bool:
    levels = ", ".join(f"'{lvl}'" for lvl in SENIORITY_LEVELS)
    checks = {
        "every clean_job posting is classified": (
            "SELECT (SELECT count(*) FROM classify_job) = (SELECT count(*) FROM clean_job)"
        ),
        "every posting has a role family": "SELECT count(*) = 0 FROM classify_job WHERE role_family IS NULL",
        "title_seniority is a known level or NULL": (
            f"SELECT count(*) = 0 FROM classify_job WHERE title_seniority NOT IN ({levels})"
        ),
    }
    ok = True
    for name, query in checks.items():
        passed = bool(con.execute(query).fetchall()[0][0])
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: %s", "passed" if passed else "FAILED", name)
    return ok


def check_skill_tables(con: duckdb.DuckDBPyConnection) -> bool:
    checks = {
        "every job_skill posting is in clean_job": (
            "SELECT count(*) = 0 FROM job_skill WHERE job_id NOT IN (SELECT job_id FROM clean_job)"
        ),
        "every job_skill skill is in skill_dictionary": (
            "SELECT count(*) = 0 FROM job_skill WHERE skill_id NOT IN (SELECT skill_id FROM skill_dictionary)"
        ),
        "every skill's category is in skill_category": (
            "SELECT count(*) = 0 FROM skill_dictionary WHERE category_id NOT IN (SELECT category_id FROM skill_category)"
        ),
    }
    ok = True
    for name, query in checks.items():
        passed = bool(con.execute(query).fetchall()[0][0])
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: %s", "passed" if passed else "FAILED", name)
    unused = con.execute(
        "SELECT skill_id FROM skill_dictionary WHERE skill_id NOT IN (SELECT skill_id FROM job_skill) ORDER BY 1"
    ).fetchall()
    if unused:
        logger.warning("Skills matching no posting: %s", ", ".join(r[0] for r in unused))
    return ok


def skill_report(con: duckdb.DuckDBPyConnection, top: int = 15) -> str:
    """Skill shares among postings with a description and no duplicate_of (the trend denominator)."""
    base = "SELECT job_id FROM clean_job WHERE has_description AND duplicate_of IS NULL"
    n = con.execute(f"SELECT count(*) FROM ({base})").fetchall()[0][0]
    shares = con.execute(
        f"""
        WITH js AS (SELECT * FROM job_skill WHERE job_id IN ({base}))
        SELECT 'any AI skill' AS measure, count(DISTINCT job_id) AS postings FROM js
            JOIN skill_dictionary USING (skill_id) WHERE is_ai_skill
        UNION ALL
        SELECT 'any AI skill except ml_mlops', count(DISTINCT job_id) FROM js
            JOIN skill_dictionary USING (skill_id) WHERE is_ai_skill AND category_id <> 'ml_mlops'
        UNION ALL
        SELECT 'no skill', {n} - count(DISTINCT job_id) FROM js
        """
    ).df()
    skills = con.execute(
        f"""
        SELECT skill_id, category_id, count(*) AS postings FROM job_skill JOIN skill_dictionary USING (skill_id)
        WHERE job_id IN ({base}) GROUP BY ALL ORDER BY postings DESC, skill_id LIMIT {top}
        """
    ).df()
    for frame in (shares, skills):
        frame["pct"] = (100 * frame["postings"] / n).round(1)
    return (
        f"Base: {n} postings with a description and no duplicate_of\n{shares.to_string(index=False)}\n\n"
        f"Top {top} skills:\n{skills.to_string(index=False)}"
    )


def classify_report(con: duckdb.DuckDBPyConnection) -> str:
    """Role family and seniority shares (all postings), and title seniority coverage by description."""
    family = con.execute(
        """
        SELECT role_family, count(*) AS postings, round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
        FROM classify_job GROUP BY 1 ORDER BY 2 DESC
        """
    ).df()
    seniority = con.execute(
        """
        SELECT coalesce(title_seniority, '(none)') AS title_seniority, count(*) AS postings,
               round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
        FROM classify_job GROUP BY 1 ORDER BY 2 DESC
        """
    ).df()
    coverage = con.execute(
        """
        SELECT CASE WHEN c.has_description THEN 'with description' ELSE 'without description' END AS postings,
               count(*) AS total,
               count(k.title_seniority) AS seniority_from_title,
               round(100.0 * count(k.title_seniority) / count(*), 1) AS pct
        FROM clean_job c JOIN classify_job k USING (job_id) GROUP BY 1 ORDER BY 1
        """
    ).df()
    return (
        f"Role family:\n{family.to_string(index=False)}\n\n"
        f"Title seniority:\n{seniority.to_string(index=False)}\n\n"
        f"Seniority from the title:\n{coverage.to_string(index=False)}"
    )


# --- CLI ----------------------------------------------------------------------------


def run_classify(skills: bool) -> None:
    settings = load_settings()
    rules = TitleRules.from_settings(settings["classify"])
    tax = load_taxonomy(project_path(settings["paths"]["skill_taxonomy"])) if skills else None
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])))
    build_classify_job(con, rules)
    ok = check_classify_job(con)
    logger.info("classify_job:\n%s", classify_report(con))
    export_needs_llm_seniority(con, project_path(settings["paths"]["exchange_dir"]) / "needs_llm_seniority.parquet")
    if tax is not None:
        build_skill_tables(con, tax)
        ok &= check_skill_tables(con)
        logger.info("Skills:\n%s", skill_report(con))
    con.close()
    if not ok:
        raise SystemExit("classify checks failed; see the log above")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-skills", action="store_true", help="classify roles and seniority only")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_classify(skills=not args.no_skills)


if __name__ == "__main__":
    main()
