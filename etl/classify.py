"""S4 classify: role family and title seniority for every posting in `clean_job`.

Rules (docs/design.md section 6; patterns in `classify` in config/settings.yaml):
- `role_family`: from the title, the first matching family in the order ML/AI, Data,
  DevOps/SRE/Platform, Mobile, Frontend, Full-stack, Backend; otherwise General SWE.
- `title_seniority`: from the title. Spans such as "Member of Technical Staff" are removed
  first, then the levels Intern, Staff+, Senior, Mid, Entry are checked in that order and the
  first match wins. NULL when no rule matches: postings with a description then go to the LLM
  step (`data/exchange/needs_llm_seniority.parquet`), the others stay Unknown.

Writes the DuckDB table `classify_job` (PK `job_id`: `role_family`, `title_seniority`) and the
exchange file `needs_llm_seniority.parquet` (docs/data_contract.md). Skill extraction
(`skill_dictionary`, `job_skill`) is added to this module separately.

Run:
    python -m etl.classify
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from etl.common import load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

SENIORITY_LEVELS = ("Intern", "Entry", "Mid", "Senior", "Staff+")


@dataclass(frozen=True)
class TitleRules:
    """Compiled role family and seniority rules from `classify` in config/settings.yaml."""

    families: list[tuple[str, re.Pattern[str]]]
    default_family: str
    strip: list[re.Pattern[str]]
    levels: list[tuple[str, list[re.Pattern[str]]]]

    @classmethod
    def from_settings(cls, cfg: dict) -> TitleRules:
        sen = cfg["seniority"]
        levels = [(lvl["name"], [re.compile(p, re.I) for p in lvl["patterns"]]) for lvl in sen["levels"]]
        unknown = {name for name, _ in levels} - set(SENIORITY_LEVELS)
        if unknown:
            raise ValueError(f"Unknown seniority levels in settings: {sorted(unknown)}")
        return cls(
            families=[(f["name"], re.compile(f["pattern"], re.I)) for f in cfg["role_family"]],
            default_family=cfg["default_role_family"],
            strip=[re.compile(p, re.I) for p in sen.get("strip", [])],
            levels=levels,
        )

    def role_family(self, title: str | None) -> str:
        title = title or ""
        for name, pattern in self.families:
            if pattern.search(title):
                return name
        return self.default_family

    def seniority(self, title: str | None) -> str | None:
        text = title or ""
        for pattern in self.strip:
            text = pattern.sub(" ", text)
        for name, patterns in self.levels:
            if any(p.search(text) for p in patterns):
                return name
        return None


def classify_titles(titles: pd.DataFrame, rules: TitleRules) -> pd.DataFrame:
    """Return `job_id`, `role_family`, `title_seniority` for a frame with `job_id` and `title`."""
    # Many postings share a title, so each distinct title is classified once.
    distinct = pd.Series(titles["title"].fillna("").unique())
    family = dict(zip(distinct, distinct.map(rules.role_family)))
    seniority = dict(zip(distinct, distinct.map(rules.seniority)))
    t = titles["title"].fillna("")
    return pd.DataFrame(
        {"job_id": titles["job_id"], "role_family": t.map(family), "title_seniority": t.map(seniority)}
    )


def build_classify_job(con: duckdb.DuckDBPyConnection, rules: TitleRules) -> int:
    """Rebuild `classify_job` from `clean_job`."""
    titles = con.execute("SELECT job_id, title FROM clean_job ORDER BY job_id").df()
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


def run_classify() -> None:
    settings = load_settings()
    rules = TitleRules.from_settings(settings["classify"])
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])))
    build_classify_job(con, rules)
    ok = check_classify_job(con)
    logger.info("classify_job:\n%s", classify_report(con))
    export_needs_llm_seniority(con, project_path(settings["paths"]["exchange_dir"]) / "needs_llm_seniority.parquet")
    con.close()
    if not ok:
        raise SystemExit("classify_job checks failed; see the log above")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    parse_args()
    run_classify()


if __name__ == "__main__":
    main()
