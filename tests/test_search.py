"""Tests for ai_services.search (fakes only, no network). Run: python -m unittest discover tests"""

import re
import unittest
from types import SimpleNamespace

from ai_services.search import NOT_REMOTE_FILTER, clamp_top_k, extract_terms, hybrid_search
from etl.common import load_settings

SETTINGS = {
    "ai": {"EMBED_MODEL": "text-embedding-3-small", "EMBED_DIM": 4},
    "agent": {"SEARCH_FULLTEXT_FIELDS": ["description_text", "title"], "SEARCH_TOP_K": 10, "SEARCH_MAX_K": 25},
    "classify": load_settings()["classify"],  # role families for validation (ai_services.vocab)
}
VECTOR = [0.1, 0.2, 0.3, 0.4]


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(embedding=VECTOR)])


class FakeOpenAI:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


class FakeContainer:
    def __init__(self, items=None):
        self.items = items if items is not None else []
        self.sql = None
        self.params = None

    def query_items(self, sql, parameters=None, enable_cross_partition_query=False, response_hook=None):
        self.sql, self.params = sql, parameters
        self.cross_partition = enable_cross_partition_query
        return iter(self.items)


def run(query="java developer", items=None, settings=SETTINGS, **kwargs):
    container, client = FakeContainer(items), FakeOpenAI()
    result = hybrid_search(container, client, settings, query, **kwargs)
    return result, container, client


class TermTest(unittest.TestCase):
    def test_drops_stopwords_and_short_tokens_and_dedupes(self):
        self.assertEqual(extract_terms("Remote roles building a multi-agent system, remote!"),
                         ["remote", "building", "multi-agent", "system"])

    def test_keeps_short_tech_terms(self):
        self.assertEqual(extract_terms("Go and C++ or C# for AI"), ["go", "c++", "c#", "ai"])

    def test_caps_term_count(self):
        self.assertEqual(len(extract_terms(" ".join(f"word{i}" for i in range(20)))), 8)

    def test_no_usable_terms(self):
        self.assertEqual(extract_terms("show me the jobs"), [])


class TopKTest(unittest.TestCase):
    def test_clamp(self):
        agent = SETTINGS["agent"]
        self.assertEqual(clamp_top_k(None, agent), 10)
        self.assertEqual(clamp_top_k(0, agent), 1)
        self.assertEqual(clamp_top_k(-5, agent), 1)
        self.assertEqual(clamp_top_k(999, agent), 25)
        self.assertEqual(clamp_top_k(7, agent), 7)

    def test_top_in_sql(self):
        _, container, _ = run(top_k=999)
        self.assertTrue(container.sql.startswith("SELECT TOP @k "))
        self.assertIn({"name": "@k", "value": 25}, container.params)


class SqlShapeTest(unittest.TestCase):
    def test_rrf_with_vector_and_one_fulltext_per_field(self):
        result, container, _ = run()
        sql = container.sql
        self.assertEqual(result.query, sql)
        self.assertIn("ORDER BY RANK RRF(VectorDistance(c.embedding, @v), ", sql)
        self.assertEqual(sql.count("FullTextScore("), 2)
        self.assertIn("FullTextScore(c.description_text, @t0, @t1)", sql)
        self.assertIn("FullTextScore(c.title, @t0, @t1)", sql)

    def test_vector_only_when_no_terms(self):
        result, container, _ = run("show me the jobs")
        self.assertNotIn("FullTextScore", container.sql)
        self.assertNotIn("RRF", container.sql)
        self.assertIn("ORDER BY VectorDistance(c.embedding, @v)", container.sql)
        self.assertIn("vector similarity only", result.note)

    def test_default_settings_search_title_too(self):
        _, container, _ = run(settings={**SETTINGS, "agent": load_settings()["agent"]})
        self.assertIn("FullTextScore(c.title, @t0, @t1)", container.sql)
        self.assertEqual(container.sql.count("FullTextScore("), 2)
        self.assertTrue(container.cross_partition)

    def test_default_filters(self):
        _, container, _ = run()
        self.assertIn("WHERE (IS_NULL(c.duplicate_of)) AND (c.is_active = true) ORDER BY", container.sql)
        for name in ("role_family", "seniority", "remote"):
            self.assertNotIn(f"c.{name} =", container.sql)

    def test_duplicate_filter_kept_without_active_only(self):
        _, container, _ = run(active_only=False)
        self.assertIn("IS_NULL(c.duplicate_of)", container.sql)
        self.assertNotIn("is_active", container.sql)

    def test_all_filters_present_parenthesised_and_bound(self):
        _, container, _ = run(role_family="DevOps/SRE/Platform", seniority="Staff+", remote=True)
        sql = container.sql
        self.assertIn(" AND (c.role_family = @role_family) AND (c.seniority = @seniority)"
                      " AND (c.remote = @remote) ORDER BY", sql)
        params = {p["name"]: p["value"] for p in container.params}
        self.assertEqual(params["@role_family"], "DevOps/SRE/Platform")
        self.assertEqual(params["@seniority"], "Staff+")
        self.assertIs(params["@remote"], True)

    def test_remote_false_keeps_null_and_missing(self):
        _, container, _ = run(remote=False)
        self.assertIn(f"AND ({NOT_REMOTE_FILTER}) ORDER BY", container.sql)
        self.assertIn("IS_NULL(c.remote)", NOT_REMOTE_FILTER)
        self.assertIn("NOT IS_DEFINED(c.remote)", NOT_REMOTE_FILTER)
        self.assertNotIn("@remote", [p["name"] for p in container.params])

    def test_or_in_duplicate_filter_stays_grouped(self):
        from ai_services import search
        saved = search.DUPLICATE_FILTER
        search.DUPLICATE_FILTER = "NOT IS_DEFINED(c.duplicate_of) OR IS_NULL(c.duplicate_of)"
        try:
            _, container, _ = run()
        finally:
            search.DUPLICATE_FILTER = saved
        self.assertIn("WHERE (NOT IS_DEFINED(c.duplicate_of) OR IS_NULL(c.duplicate_of)) AND (c.is_active = true)",
                      container.sql)

    def test_projection_excludes_embedding_and_full_description(self):
        _, container, _ = run()
        select = container.sql.split(" FROM c ")[0]
        self.assertNotRegex(select, r"c\.embedding\b(?!_source)")
        self.assertNotRegex(select, r"c\.description_text(?!,\s*0)")
        self.assertIn("SUBSTRING(c.description_text, 0, 300)", select)


class BindingTest(unittest.TestCase):
    def test_user_text_never_in_sql(self):
        query = "kotlin'); DROP xyzzy -- engineer"
        _, container, client = run(query)
        for token in ("kotlin", "xyzzy", "drop", "engineer"):
            self.assertNotIn(token, container.sql.lower())
        values = [p["value"] for p in container.params if re.fullmatch(r"@t\d+", p["name"])]
        self.assertIn("kotlin", values)
        self.assertIn("xyzzy", values)

    def test_vector_bound_and_embed_call(self):
        _, container, client = run()
        self.assertEqual(container.params[0], {"name": "@v", "value": VECTOR})
        self.assertEqual(client.embeddings.calls, [
            {"model": "text-embedding-3-small", "input": ["java developer"], "dimensions": 4}])

    def test_bad_fulltext_field_in_settings_rejected(self):
        bad = {**SETTINGS, "agent": {**SETTINGS["agent"], "SEARCH_FULLTEXT_FIELDS": ["title) OR 1=1 --"]}}
        with self.assertRaises(ValueError):
            run(settings=bad)


class ValidationTest(unittest.TestCase):
    def test_invalid_role_family(self):
        with self.assertRaises(ValueError):
            run(role_family="Backend Engineer")

    def test_invalid_seniority(self):
        with self.assertRaises(ValueError):
            run(seniority="Lead")

    def test_vocab_values_accepted(self):
        run(role_family="General SWE", seniority="Unknown")

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            run("   ")


class ResultTest(unittest.TestCase):
    ITEMS = [
        {"job_id": "a", "title": "Java Developer", "embedding_source": "description"},
        {"job_id": "b", "title": "Java Engineer", "embedding_source": "title", "embedding": [1.0]},
    ]

    def test_tool_result_fields(self):
        result, _, _ = run(items=self.ITEMS)
        self.assertEqual(result.tool, "hybrid_search")
        self.assertEqual(result.ru, 0.0)
        self.assertEqual(result.params["@v"], "<4-d vector>")
        self.assertEqual(result.params["@k"], 10)
        self.assertEqual(result.params["@t0"], "java")
        self.assertEqual(result.params["@t1"], "developer")
        self.assertEqual(len(result.rows), 2)

    def test_title_only_flag_and_note(self):
        result, _, _ = run(items=self.ITEMS)
        self.assertEqual([r["title_only"] for r in result.rows], [False, True])
        self.assertNotIn("embedding", result.rows[1])
        self.assertIn("title only", result.note)

    def test_no_rows_note(self):
        result, _, _ = run(items=[])
        self.assertEqual(result.rows, [])
        self.assertIn("No matching postings", result.note)

    def test_no_note_for_plain_results(self):
        result, _, _ = run(items=self.ITEMS[:1])
        self.assertIsNone(result.note)


if __name__ == "__main__":
    unittest.main()
