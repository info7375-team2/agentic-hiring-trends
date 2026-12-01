"""Tests for the S7 document builders in etl.load (no Cosmos connection)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from etl.load import (
    JOB_FIELDS, container_definitions, embedding_values, fix_hint, iter_job_documents, partition_key_value, policy_differences,
    setup, small_container_documents,
)
from etl.common import load_settings

DIM = 4
WD = "workday:acme/wd5/ext"
WD_JOB = "workday:acme:/job/Austin-TX/Software-Engineer_R1"

# job_id, company_id, locations, has_description, duplicate_of, duplicate_reason, posted_month
JOBS = [
    ("greenhouse:sp:1", "greenhouse:sp", ["Denver, CO"], True, None, None, "2025-05"),
    ("greenhouse:sp:2", "greenhouse:sp", ["Austin, TX"], True, "greenhouse:sp:1", "location_copy", "2025-05"),
    ("greenhouse:sp:3", "greenhouse:sp", ["Boston, MA", "Austin, TX"], True, "greenhouse:sp:1", "location_copy", "2025-05"),
    # A copy in the kept posting's own city: not listed in copy_locations, still counted.
    ("greenhouse:sp:4", "greenhouse:sp", ["Denver, CO"], True, "greenhouse:sp:1", "location_copy", "2025-05"),
    # Another company_id's repeat of the job: a duplicate, but not a location copy.
    ("ashby:sp:9", "ashby:sp", ["Denver, CO"], True, "greenhouse:sp:1", "other_company", "2025-05"),
    (WD_JOB, WD, ["Austin, TX"], False, None, None, "2026-10"),
    ("lever:old:1", "lever:old", ["Seattle, WA"], True, None, None, "2016-03"),   # pre-2023: still a job
    ("lever:old:2", "lever:old", ["Seattle, WA"], True, None, None, "2026-01"),   # no embedding yet
]


def build_tables(con: duckdb.DuckDBPyConnection) -> None:
    rows = []
    for job_id, company_id, locations, has_desc, dup, reason, month in JOBS:
        rows.append({
            "job_id": job_id, "company_id": company_id, "company_name": "Acme", "title": "Software Engineer",
            "source": company_id.split(":")[0], "apply_url": f"https://example.com/{job_id}",
            "department": None, "locations": locations, "remote": None, "employment_type": None,
            "posted_at": f"{month}-01T10:00:00Z", "updated_at": None, "posted_month": month,
            "first_seen_date": pd.Timestamp("2026-04-17").date(), "last_seen_date": pd.Timestamp("2026-10-31").date(),
            "is_active": True, "salary_min": None, "salary_max": None, "salary_currency": None,
            "salary_period": None, "description_text": "Build things." if has_desc else None,
            "duplicate_of": dup, "duplicate_reason": reason,
        })
    con.register("jobs_df", pd.DataFrame(rows))
    con.execute("""CREATE TABLE clean_job AS SELECT * REPLACE (
        CAST(department AS VARCHAR) AS department, CAST(remote AS BOOLEAN) AS remote,
        CAST(employment_type AS VARCHAR) AS employment_type, CAST(updated_at AS VARCHAR) AS updated_at,
        CAST(salary_min AS DOUBLE) AS salary_min, CAST(salary_max AS DOUBLE) AS salary_max,
        CAST(salary_currency AS VARCHAR) AS salary_currency, CAST(salary_period AS VARCHAR) AS salary_period,
        CAST(duplicate_of AS VARCHAR) AS duplicate_of, CAST(duplicate_reason AS VARCHAR) AS duplicate_reason)
        FROM jobs_df""")
    con.execute("CREATE TABLE classify_job AS SELECT job_id, 'DevOps/SRE/Platform' AS role_family FROM clean_job")
    con.execute("""CREATE TABLE job_seniority AS SELECT job_id,
        CASE WHEN job_id = 'greenhouse:sp:1' THEN 'Mid' ELSE 'Unknown' END AS seniority,
        CASE WHEN job_id = 'greenhouse:sp:1' THEN 3.0 END AS min_years_experience FROM clean_job""")
    con.execute("""CREATE TABLE job_skill AS SELECT * FROM (VALUES
        ('greenhouse:sp:1', 'python'), ('greenhouse:sp:1', 'mcp'), ('greenhouse:sp:1', 'aws')) t(job_id, skill_id)""")
    con.execute("""CREATE TABLE agg_company AS SELECT * FROM (VALUES
        ('greenhouse:sp', 'greenhouse', 'sp', 'Speech Co', 1, 1),
        ('workday:acme/wd5/ext', 'workday', 'acme/wd5/ext', 'Acme', 1, 0))
        t(company_id, source, source_slug, company_name, job_count, ai_job_count)""")
    con.execute("""CREATE TABLE skill_dictionary AS SELECT * FROM (VALUES
        ('mcp', 'MCP (Model Context Protocol)', 'agentic_ai', true)) t(skill_id, skill_name, category_id, is_ai_skill)""")
    con.execute("CREATE TABLE skill_category AS SELECT * FROM (VALUES ('agentic_ai', 'Agentic AI')) t(category_id, category_name)")
    con.execute("""CREATE TABLE agg_skill_trend AS SELECT * FROM (VALUES
        ('skill:mcp|2026-10|month|role_family=DevOps/SRE/Platform', 'skill:mcp', '2026-10', 'month',
         'role_family', 'DevOps/SRE/Platform', 25, 732, 3.415))
        t(id, skill_id, period, period_type, segment_type, segment_value, job_count, total_jobs, prevalence_pct)""")
    con.execute("""CREATE TABLE agg_category_trend AS SELECT * FROM (VALUES
        ('cat:ai_any|2023|year|all=all', 'cat:ai_any', '2023', 'year', 'all', 'all', 65, 216, 30.093))
        t(id, category_id, period, period_type, segment_type, segment_value, job_count, total_jobs, prevalence_pct)""")


def write_embeddings(path: Path) -> None:
    ids = [j[0] for j in JOBS if j[0] != "lever:old:2"]
    sources = ["title" if j[0] == WD_JOB else "description" for j in JOBS if j[0] != "lever:old:2"]
    table = pa.table({
        "job_id": ids,
        "embedding": pa.array([[0.5, -0.25, 0.125, 0.0]] * len(ids), type=pa.list_(pa.float32())),
        "embedding_source": sources,
    })
    pq.write_table(table, path)


class LoadDocumentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.embeddings = Path(cls.tmp.name) / "embeddings.parquet"
        write_embeddings(cls.embeddings)
        cls.con = duckdb.connect()
        build_tables(cls.con)
        with cls.assertLogs("etl.load", level="WARNING") as cls.logs:
            batches = list(iter_job_documents(cls.con, cls.embeddings, DIM, batch_size=3))
        cls.batches = batches
        cls.jobs = {d["job_id"]: d for b in batches for d in b}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()
        cls.tmp.cleanup()

    def test_fields_and_order(self) -> None:
        for doc in self.jobs.values():
            self.assertEqual(tuple(doc), JOB_FIELDS)

    def test_batches(self) -> None:
        self.assertTrue(all(len(b) <= 3 for b in self.batches))

    def test_posting_without_embedding_is_skipped(self) -> None:
        self.assertNotIn("lever:old:2", self.jobs)
        self.assertIn("1 postings skipped", self.logs.output[0])

    def test_pre_2023_posting_is_written(self) -> None:
        self.assertEqual(self.jobs["lever:old:1"]["posted_month"], "2016-03")

    def test_workday_ids(self) -> None:
        doc = self.jobs[WD_JOB]
        self.assertEqual(doc["id"], "workday:acme:%2Fjob%2FAustin-TX%2FSoftware-Engineer_R1")
        self.assertEqual(doc["job_id"], WD_JOB)
        self.assertEqual(doc["company_id"], WD)          # partition key keeps the original value
        self.assertEqual(partition_key_value(doc, "/company_id"), WD)

    def test_no_description(self) -> None:
        doc = self.jobs[WD_JOB]
        self.assertIsNone(doc["description_text"])
        self.assertEqual(doc["embedding_source"], "title")
        self.assertEqual(doc["skill_ids"], [])

    def test_values(self) -> None:
        doc = self.jobs["greenhouse:sp:1"]
        self.assertEqual(doc["skill_ids"], ["skill:aws", "skill:mcp", "skill:python"])
        self.assertEqual(doc["role_family"], "DevOps/SRE/Platform")
        self.assertEqual((doc["seniority"], doc["min_years_experience"]), ("Mid", 3.0))
        self.assertEqual((doc["first_seen_date"], doc["last_seen_date"]), ("2026-04-17", "2026-10-31"))
        self.assertEqual(doc["posted_at"], "2025-05-01T10:00:00Z")
        self.assertEqual(doc["embedding"], [0.5, -0.25, 0.125, 0.0])
        self.assertIsNone(doc["duplicate_of"])
        self.assertIsNone(doc["salary_min"])

    def test_copy_fields_of_kept_job(self) -> None:
        doc = self.jobs["greenhouse:sp:1"]
        self.assertEqual(doc["copy_count"], 3)                       # sp:2, sp:3, sp:4; not ashby:sp:9
        self.assertEqual(doc["copy_locations"], ["Austin, TX", "Boston, MA"])   # distinct, sorted, not Denver

    def test_copy_fields_of_copies_and_others(self) -> None:
        for job_id in ("greenhouse:sp:2", "ashby:sp:9", WD_JOB):
            with self.subTest(job_id=job_id):
                self.assertEqual((self.jobs[job_id]["copy_count"], self.jobs[job_id]["copy_locations"]), (0, []))
        self.assertEqual(self.jobs["greenhouse:sp:2"]["duplicate_of"], "greenhouse:sp:1")
        self.assertEqual(self.jobs["ashby:sp:9"]["duplicate_of"], "greenhouse:sp:1")

    def test_embedding_values_round_trip_float32(self) -> None:
        import json
        import numpy as np
        rng = np.random.default_rng(7)
        values = (rng.standard_normal(1536) * 0.03).astype(np.float32)
        short = embedding_values(values.tolist())
        self.assertTrue(np.array_equal(np.asarray(json.loads(json.dumps(short)), dtype=np.float32), values))
        self.assertLess(len(json.dumps(short)), len(json.dumps(values.tolist())))
        self.assertEqual(embedding_values([-0.0170135498046875]), [-0.0170135498])

    def test_selected_job_ids(self) -> None:
        docs = [d for b in iter_job_documents(self.con, self.embeddings, DIM, 10, [WD_JOB]) for d in b]
        self.assertEqual([d["job_id"] for d in docs], [WD_JOB])

    def test_wrong_embedding_length(self) -> None:
        with self.assertRaises(ValueError):
            list(iter_job_documents(self.con, self.embeddings, DIM + 1, 10, [WD_JOB]))

    def test_companies(self) -> None:
        docs = {d["company_id"]: d for d in small_container_documents(self.con, "companies")}
        self.assertEqual(docs[WD]["id"], "workday:acme%2Fwd5%2Fext")
        self.assertEqual(set(docs[WD]), {"id", "company_id", "source", "source_slug", "company_name",
                                         "job_count", "ai_job_count"})

    def test_skills_and_categories(self) -> None:
        self.assertEqual(small_container_documents(self.con, "skills"), [
            {"id": "skill:mcp", "name": "MCP (Model Context Protocol)", "category_id": "cat:agentic_ai",
             "is_ai_skill": True}])
        self.assertEqual(small_container_documents(self.con, "skill_categories"),
                         [{"id": "cat:agentic_ai", "name": "Agentic AI"}])

    def test_trends(self) -> None:
        skill = small_container_documents(self.con, "skill_trends")[0]
        self.assertEqual(skill["id"], "skill:mcp|2026-10|month|role_family=DevOps%2FSRE%2FPlatform")
        self.assertEqual(skill["segment_value"], "DevOps/SRE/Platform")
        self.assertEqual(partition_key_value(skill, "/skill_id"), "skill:mcp")
        category = small_container_documents(self.con, "category_trends")[0]
        self.assertEqual(set(category), {"id", "category_id", "period", "period_type", "segment_type",
                                         "segment_value", "job_count", "total_jobs", "prevalence_pct"})

    def test_unknown_container(self) -> None:
        with self.assertRaises(ValueError):
            small_container_documents(self.con, "jobz")

    def test_settings_match_design(self) -> None:
        settings = load_settings()
        containers = settings["load"]["containers"]
        self.assertEqual({k: v["partition_key"] for k, v in containers.items()}, {
            "jobs": "/company_id", "companies": "/id", "skills": "/id", "skill_categories": "/id",
            "skill_trends": "/skill_id", "category_trends": "/category_id"})
        agent = settings["agent"]
        self.assertEqual({agent["JOBS_CONTAINER"], agent["SKILL_TRENDS_CONTAINER"],
                          agent["CATEGORY_TRENDS_CONTAINER"]} - set(containers), set())
        total = settings["load"]["database_throughput"] + sum(v.get("throughput", 0) for v in containers.values())
        self.assertLessEqual(total, 1000)   # free tier



class FakeThroughput:
    def __init__(self, value: int | None) -> None:
        self.offer_throughput = value


class FakeContainer:
    def __init__(self, properties: dict, throughput: int | None) -> None:
        self.properties, self.throughput = properties, throughput

    def read(self) -> dict:
        return self.properties

    def get_throughput(self) -> FakeThroughput:
        return FakeThroughput(self.throughput)


class FakeDatabase:
    """Records create calls; returns Cosmos-shaped properties of what was asked for (or `existing`)."""

    def __init__(self, throughput: int, existing: dict[str, dict] | None = None) -> None:
        self.throughput, self.existing, self.calls = throughput, existing or {}, []

    def get_throughput(self) -> FakeThroughput:
        return FakeThroughput(self.throughput)

    def create_container_if_not_exists(self, **kwargs) -> FakeContainer:
        self.calls.append(kwargs)
        name = kwargs["id"]
        if name in self.existing:
            return FakeContainer(self.existing[name], kwargs.get("offer_throughput"))
        index = dict(kwargs.get("indexing_policy") or {})
        return FakeContainer({
            "id": name, "partitionKey": {"paths": [kwargs["partition_key"]["paths"][0]], "kind": "Hash"},
            "vectorEmbeddingPolicy": kwargs.get("vector_embedding_policy"),
            "fullTextPolicy": kwargs.get("full_text_policy"), "indexingPolicy": index,
        }, kwargs.get("offer_throughput"))


class FakeClient:
    def __init__(self, database: FakeDatabase) -> None:
        self.database, self.created = database, []

    def create_database_if_not_exists(self, name: str, offer_throughput: int) -> FakeDatabase:
        self.created.append((name, offer_throughput))
        return self.database


class SetupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings()
        self.defs = container_definitions(self.settings)

    def test_jobs_policies(self) -> None:
        policies = self.defs["jobs"]["policies"]
        self.assertEqual(policies["vector_embedding_policy"]["vectorEmbeddings"], [
            {"path": "/embedding", "dataType": "float32", "distanceFunction": "cosine",
             "dimensions": self.settings["ai"]["EMBED_DIM"]}])
        index = policies["indexing_policy"]
        self.assertEqual(index["vectorIndexes"], [{"path": "/embedding", "type": "diskANN"}])
        self.assertIn({"path": "/embedding/*"}, index["excludedPaths"])
        # Full-text paths are the ones hybrid search scores.
        fields = [f"/{f}" for f in self.settings["agent"]["SEARCH_FULLTEXT_FIELDS"]]
        self.assertEqual([p["path"] for p in index["fullTextIndexes"]], fields)
        self.assertEqual([p["path"] for p in policies["full_text_policy"]["fullTextPaths"]], fields)
        self.assertEqual(fields, ["/description_text", "/title"])

    def test_only_jobs_has_policies_and_throughput(self) -> None:
        for name, d in self.defs.items():
            with self.subTest(container=name):
                self.assertEqual(bool(d["policies"]), name == "jobs")
                self.assertEqual(d["throughput"], 600 if name == "jobs" else None)

    def test_throughput_over_free_tier(self) -> None:
        self.settings["load"]["database_throughput"] = 700
        with self.assertRaises(ValueError):
            container_definitions(self.settings)

    def test_fix_hint(self) -> None:
        self.assertIn("in place", fix_hint("throughput 400 RU/s, expected 600"))
        self.assertIn("--fulltext-index on", fix_hint("full-text indexes [], expected [...]"))
        self.assertIn("recreate", fix_hint("partition key ['/id'], expected ['/company_id']"))
        self.assertIn("recreate", fix_hint("vector embedding policy None, expected [...]"))

    def test_setup_creates_everything(self) -> None:
        db = FakeDatabase(400)
        client = FakeClient(db)
        self.assertTrue(setup(self.settings, client))
        self.assertEqual(client.created, [("jobmarket", 400)])
        calls = {c["id"]: c for c in db.calls}
        self.assertEqual(set(calls), set(self.defs))
        self.assertEqual(calls["jobs"]["offer_throughput"], 600)
        self.assertIn("vector_embedding_policy", calls["jobs"])
        self.assertNotIn("offer_throughput", calls["companies"])
        self.assertNotIn("vector_embedding_policy", calls["skill_trends"])

    def test_existing_container_without_vector_policy_fails(self) -> None:
        existing = {"jobs": {"partitionKey": {"paths": ["/company_id"]}, "indexingPolicy": {}}}
        with self.assertLogs("etl.load", level="ERROR"):
            self.assertFalse(setup(self.settings, FakeClient(FakeDatabase(600, existing))))

    def test_policy_differences(self) -> None:
        jobs = self.defs["jobs"]
        policies = jobs["policies"]
        good = {"partitionKey": {"paths": ["/company_id"]},
                "vectorEmbeddingPolicy": policies["vector_embedding_policy"],
                "fullTextPolicy": policies["full_text_policy"],
                "indexingPolicy": policies["indexing_policy"]}
        self.assertEqual(policy_differences(good, jobs), [])
        wrong_key = {**good, "partitionKey": {"paths": ["/id"]}}
        self.assertEqual(len(policy_differences(wrong_key, jobs)), 1)
        no_title = {**good, "fullTextPolicy": {"fullTextPaths": [{"path": "/description_text", "language": "en-US"}]}}
        self.assertEqual(len(policy_differences(no_title, jobs)), 1)
        self.assertEqual(policy_differences({"partitionKey": {"paths": ["/id"]}}, self.defs["companies"]), [])


if __name__ == "__main__":
    unittest.main()
