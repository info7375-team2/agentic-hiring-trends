"""Tests for etl.aggregate on a small hand-built staging database."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from etl.aggregate import AggregateConfig, last_complete_month, run_aggregate

CFG = AggregateConfig(
    first_year=2023, last_year=2026, month_start="2026-01", last_month="2026-10",
    cutoff=date(2026, 4, 17), headline_sources=("greenhouse", "lever", "ashby"),
    min_denominator=1, min_shared=2, min_uses=1, ai_any=False,
    role_families=("ML/AI", "Data", "DevOps/SRE/Platform", "Mobile", "Full-stack", "Frontend", "Backend",
                   "General SWE"),
)

# job_id, source, company, posted_month, first_seen, has_description, duplicate_of, role_family,
# title_seniority, skills
JOBS = [
    ("j1", "greenhouse", "A", "2026-05", "2026-05-02", True, None, "Backend", "Senior", ["python", "mcp"]),
    ("j2", "greenhouse", "A", "2026-05", "2026-05-03", True, None, "Backend", None, ["python", "pytorch"]),
    # Open on the cutoff date: in the 2026 year bucket, not in the April month.
    ("j3", "greenhouse", "B", "2026-04", "2026-04-17", True, None, "ML/AI", None, ["python", "mcp"]),
    # Posted before the cutoff month: in the (partial) February month.
    ("j4", "greenhouse", "B", "2026-02", "2026-04-17", True, None, "ML/AI", "Entry", ["python"]),
    # Not a headline source: graph only.
    ("j5", "workday", "C", "2026-05", "2026-05-04", True, None, "ML/AI", "Senior", ["python", "mcp"]),
    # No description: Unknown, no LLM, only in HIRES_FOR.
    ("j6", "greenhouse", "A", "2026-05", "2026-05-05", False, None, "Backend", None, ["python"]),
    # Duplicate: left out everywhere.
    ("j7", "greenhouse", "A", "2026-05", "2026-05-06", True, "j1", "Backend", "Senior", ["python", "mcp"]),
    # Before first_year: left out.
    ("j8", "greenhouse", "D", "2022-06", "2026-04-17", True, None, "Backend", "Senior", ["python"]),
    # Incomplete month: in the 2026 year bucket, not in the month series.
    ("j9", "greenhouse", "A", "2026-11", "2026-11-02", True, None, "Backend", "Mid", ["react"]),
    ("j10", "lever", "E", "2023-03", "2026-04-17", True, None, "Frontend", "Senior", ["react"]),
]
LLM = [("j1", "Entry", 0.0), ("j2", "Mid", 3.0), ("j6", "Senior", 6.0)]
SKILLS = [("python", "Python", "languages", False), ("react", "React", "frameworks", False),
          ("mcp", "MCP", "agentic_ai", True), ("pytorch", "PyTorch", "ml_mlops", True)]
CATEGORIES = [("languages", "Languages", False), ("frameworks", "Frameworks", False),
              ("agentic_ai", "Agentic AI", True), ("ml_mlops", "ML & MLOps", True)]


def build_db(con: duckdb.DuckDBPyConnection) -> None:
    jobs = pd.DataFrame(JOBS, columns=["job_id", "source", "company", "posted_month", "first_seen", "has_description",
                                       "duplicate_of", "role_family", "title_seniority", "skills"])
    clean = pd.DataFrame({
        "job_id": jobs["job_id"], "company_id": jobs["source"] + ":" + jobs["company"].str.lower(),
        "company_name": jobs["company"], "source": jobs["source"], "source_slug": jobs["company"].str.lower(),
        "posted_month": jobs["posted_month"], "first_seen_date": pd.to_datetime(jobs["first_seen"]).dt.date,
        "has_description": jobs["has_description"], "duplicate_of": jobs["duplicate_of"],
    })
    con.register("clean_df", clean)
    con.execute("CREATE TABLE clean_job AS SELECT * FROM clean_df")
    con.register("classify_df", jobs[["job_id", "role_family", "title_seniority"]])
    con.execute("CREATE TABLE classify_job AS SELECT job_id, role_family, CAST(title_seniority AS VARCHAR) AS "
                "title_seniority FROM classify_df")
    con.register("js_df", jobs[["job_id", "skills"]].explode("skills").rename(columns={"skills": "skill_id"}))
    con.execute("CREATE TABLE job_skill AS SELECT * FROM js_df")
    con.register("sd_df", pd.DataFrame(SKILLS, columns=["skill_id", "skill_name", "category_id", "is_ai_skill"]))
    con.execute("CREATE TABLE skill_dictionary AS SELECT * FROM sd_df")
    con.register("sc_df", pd.DataFrame(CATEGORIES, columns=["category_id", "category_name", "is_ai"]))
    con.execute("CREATE TABLE skill_category AS SELECT * FROM sc_df")


class AggregateTest(unittest.TestCase):
    def run_with(self, cfg: AggregateConfig = CFG) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exchange = Path(self.tmp.name)
        pd.DataFrame(LLM, columns=["job_id", "seniority", "min_years_experience"]).to_parquet(
            self.exchange / "llm_seniority.parquet")
        self.con = duckdb.connect()
        self.addCleanup(self.con.close)
        build_db(self.con)
        with self.assertLogs("etl.aggregate", level="INFO") as logs:
            run_aggregate(self.con, cfg, self.exchange)
        # j3 has a description and no title level, and no LLM row.
        self.assertTrue(any("1 postings with a description and no title level" in m for m in logs.output))

    def setUp(self) -> None:
        self.run_with()

    def q(self, sql: str, params: list | None = None) -> list[tuple]:
        return self.con.execute(sql, params or []).fetchall()

    def trend(self, subject: str, period: str, period_type: str, segment: str = "segment_type = 'all'",
              table: str = "agg_skill_trend", key: str = "skill_id") -> tuple | None:
        rows = self.q(f"SELECT job_count, total_jobs, prevalence_pct FROM {table} WHERE {key} = ? AND period = ? "
                      f"AND period_type = ? AND {segment}", [subject, period, period_type])
        return rows[0] if rows else None

    # --- seniority

    def test_seniority_title_then_llm_then_unknown(self) -> None:
        rows = dict((r[0], r[1:]) for r in self.q("SELECT * FROM job_seniority"))
        self.assertEqual(rows["j1"], ("Senior", "title", None))   # LLM row ignored
        self.assertEqual(rows["j2"], ("Mid", "llm", 3.0))
        self.assertEqual(rows["j3"], ("Unknown", "none", None))   # LLM missing
        self.assertEqual(rows["j6"], ("Unknown", "none", None))   # no description: LLM ignored
        self.assertEqual(len(rows), len(JOBS))

    # --- trends

    def test_trend_ids_and_values(self) -> None:
        row = self.q("SELECT id, period_type, segment_type, segment_value FROM agg_skill_trend "
                     "WHERE skill_id = 'skill:mcp' AND period = '2026' AND segment_type = 'role_family' "
                     "AND segment_value = 'ML/AI'")
        self.assertEqual(row, [("skill:mcp|2026|year|role_family=ML/AI", "year", "role_family", "ML/AI")])

    def test_year_bucket_uses_headline_sources_with_description(self) -> None:
        # j1, j2, j3, j4, j9: not j5 (Workday), j6 (no description), j7 (duplicate).
        self.assertEqual(self.trend("skill:mcp", "2026", "year"), (2, 5, 40.0))
        self.assertEqual(self.trend("skill:react", "2023", "year"), (1, 1, 100.0))
        self.assertIsNone(self.trend("skill:python", "2022", "year"))

    def test_month_series(self) -> None:
        months = [r[0] for r in self.q("SELECT DISTINCT period FROM agg_skill_trend WHERE period_type = 'month' "
                                       "ORDER BY 1")]
        # February is before the cutoff month (all postings); j3 (April) was open on the cutoff
        # date; November is not complete.
        self.assertEqual(months, ["2026-02", "2026-05"])
        self.assertEqual(self.trend("skill:python", "2026-05", "month"), (2, 2, 100.0))

    def test_zero_counts_are_written(self) -> None:
        self.assertEqual(self.trend("skill:react", "2026-05", "month"), (0, 2, 0.0))

    def test_seniority_segment(self) -> None:
        self.assertEqual(self.trend("skill:mcp", "2026", "year", "segment_type = 'seniority' AND segment_value = 'Unknown'"),
                         (1, 1, 100.0))

    def test_category_trend(self) -> None:
        self.assertEqual(self.trend("cat:agentic_ai", "2026", "year", table="agg_category_trend", key="category_id"),
                         (2, 5, 40.0))
        self.assertIsNone(self.trend("cat:ai_any", "2026", "year", table="agg_category_trend", key="category_id"))

    def test_ai_any_series(self) -> None:
        self.run_with(replace(CFG, ai_any=True))
        kw = {"table": "agg_category_trend", "key": "category_id"}
        self.assertEqual(self.trend("cat:ai_any", "2026", "year", **kw), (3, 5, 60.0))
        self.assertEqual(self.trend("cat:ai_any_excl_mlops", "2026", "year", **kw), (2, 5, 40.0))

    def test_small_cells_are_left_out(self) -> None:
        self.run_with(replace(CFG, min_denominator=2))
        self.assertIsNone(self.trend("skill:python", "2026-02", "month"))
        self.assertIsNone(self.trend("skill:react", "2023", "year"))
        self.assertEqual(self.trend("skill:python", "2026-05", "month"), (2, 2, 100.0))

    # --- counts and graph

    def test_cooccurrence_uses_all_sources(self) -> None:
        # 2026 with a description, all sources: j1, j2, j3, j4, j5, j9 (N = 6); python 5, mcp 3, both 3.
        self.assertEqual(self.q("SELECT period, skill_a, skill_b, count, lift FROM agg_cooccurrence"),
                         [("2026", "mcp", "python", 3, 1.2)])

    def test_company_and_role_counts(self) -> None:
        self.assertEqual(self.q("SELECT job_count FROM agg_company_skill WHERE company_id = 'greenhouse:a' "
                                "AND period = '2026' AND skill_id = 'python'"), [(2,)])
        self.assertEqual(self.q("SELECT job_count FROM agg_company_role WHERE company_id = 'greenhouse:a' "
                                "AND period = '2026' AND role_family = 'Backend'"), [(4,)])   # incl. j6
        self.assertEqual(self.q("SELECT seniority, job_count FROM agg_role_skill WHERE role_family = 'Backend' "
                                "AND period = '2026' AND skill_id = 'python' ORDER BY 1"), [("Mid", 1), ("Senior", 1)])
        self.assertEqual(self.q("SELECT job_count, ai_job_count FROM agg_company WHERE company_id = 'greenhouse:a'"),
                         [(4, 2)])

    def test_min_uses_job_count(self) -> None:
        self.run_with(replace(CFG, min_uses=2))
        self.assertEqual(self.q("SELECT company_id, skill_id FROM agg_company_skill ORDER BY 1"),
                         [("greenhouse:a", "python"), ("greenhouse:b", "python")])

    def test_graph_files(self) -> None:
        v = pd.read_parquet(self.exchange / "graph_vertices.parquet")
        e = pd.read_parquet(self.exchange / "graph_edges.parquet")
        self.assertEqual(list(v.columns), ["id", "label", "name", "is_ai_skill"])
        self.assertEqual(list(e.columns), ["label", "out_id", "in_id", "period", "seniority", "job_count", "count", "lift"])
        companies = set(v.loc[v["label"] == "Company", "id"])
        self.assertEqual(companies, {"greenhouse:a", "greenhouse:b", "workday:c", "lever:e"})   # not D (2022)
        self.assertIn("role:DevOps/SRE/Platform", set(v["id"]))
        self.assertTrue(v.loc[v["id"] == "skill:mcp", "is_ai_skill"].item())
        self.assertEqual(len(e[e["label"] == "BELONGS_TO"]), len(SKILLS))
        self.assertTrue(e.loc[e["label"] == "BELONGS_TO", "period"].isna().all())
        co = e[e["label"] == "CO_OCCURS_WITH"]
        self.assertEqual(co[["out_id", "in_id", "period", "count"]].values.tolist(),
                         [["skill:mcp", "skill:python", "2026", 3]])
        self.assertTrue(set(e["out_id"]).union(e["in_id"]) <= set(v["id"]))
        self.assertEqual(sorted(e.loc[e["label"] == "REQUIRES", "seniority"].unique()),
                         ["Entry", "Mid", "Senior", "Unknown"])


class LastCompleteMonthTest(unittest.TestCase):
    def test_last_complete_month(self) -> None:
        self.assertEqual(last_complete_month(date(2026, 10, 31)), "2026-10")
        self.assertEqual(last_complete_month(date(2026, 11, 12)), "2026-10")
        self.assertEqual(last_complete_month(date(2026, 12, 31)), "2026-12")
        self.assertEqual(last_complete_month(date(2027, 1, 1)), "2026-12")


if __name__ == "__main__":
    unittest.main()
