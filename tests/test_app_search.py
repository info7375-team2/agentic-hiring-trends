"""Tests for the Job search page logic and a headless smoke test (no network).

Run: python -m unittest discover tests
"""

import unittest
from pathlib import Path
from unittest import mock

from app.views.search_data import (card_caption, keyword_score, load_sample_jobs, other_locations, remote_value,
                                   results_table, sample_search, top_k_bounds)
from etl.common import load_settings

SETTINGS = load_settings()
DOCS = load_sample_jobs()
PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "search.py"


def ids(result):
    return [r["job_id"] for r in result.rows]


def by_id(job_id):
    return next(d for d in DOCS if d["job_id"] == job_id)


class SampleFixtureTest(unittest.TestCase):
    def test_fixture_is_labelled_and_shaped_like_jobs(self):
        self.assertGreaterEqual(len(DOCS), 10)
        for d in DOCS:
            for field in ("id", "job_id", "company_id", "title", "role_family", "seniority", "locations",
                          "is_active", "posted_month", "embedding_source", "duplicate_of"):
                self.assertIn(field, d)
            self.assertNotIn("embedding", d)

    def test_missing_duplicate_of_is_dropped_like_cosmos_is_null(self):
        doc = {k: v for k, v in by_id(DOCS[0]["job_id"]).items() if k != "duplicate_of"}
        self.assertEqual(sample_search([doc], SETTINGS, doc["title"], active_only=False).rows, [])
        self.assertTrue(sample_search([{**doc, "duplicate_of": None}], SETTINGS, doc["title"],
                                      active_only=False).rows)

    def test_fixture_covers_the_filter_cases(self):
        self.assertTrue(any(d["duplicate_of"] for d in DOCS))
        self.assertTrue(any(not d["is_active"] for d in DOCS))
        self.assertTrue(any(d["remote"] is None for d in DOCS))
        self.assertTrue(any(d["embedding_source"] == "title" for d in DOCS))


class SampleSearchTest(unittest.TestCase):
    def search(self, query="engineer", **kw):
        return sample_search(DOCS, SETTINGS, query, **kw)

    def test_returns_hybrid_search_result_shape(self):
        result = self.search("llm agents")
        self.assertEqual(result.tool, "hybrid_search")
        self.assertEqual(result.ru, 0.0)
        self.assertTrue(result.rows)
        for row in result.rows:
            self.assertNotIn("description_text", row)
            self.assertNotIn("embedding", row)
            self.assertIn("title_only", row)
            self.assertIn("description_snippet", row)
        self.assertIn("Sample stand-in", result.note)

    def test_title_hits_rank_first(self):
        top = self.search("agent").rows[0]
        self.assertIn("agent", top["title"].lower())

    def test_duplicates_always_hidden(self):
        dups = {d["job_id"] for d in DOCS if d["duplicate_of"]}
        for active_only in (True, False):
            self.assertFalse(dups & set(ids(self.search("agent engineer", active_only=active_only))))

    def test_active_only_hides_closed_postings(self):
        closed = {d["job_id"] for d in DOCS if not d["is_active"]}
        self.assertFalse(closed & set(ids(self.search("agents"))))
        self.assertTrue(closed & set(ids(self.search("agents", active_only=False))))

    def test_remote_filters(self):
        remote_true = [by_id(i)["remote"] for i in ids(self.search(remote=True, top_k=25))]
        self.assertTrue(remote_true)
        self.assertTrue(all(r is True for r in remote_true))
        not_remote = [by_id(i)["remote"] for i in ids(self.search(remote=False, top_k=25))]
        self.assertIn(None, not_remote)  # null remote counts as not remote
        self.assertNotIn(True, not_remote)

    def test_role_and_seniority_filters(self):
        result = self.search("engineer", role_family="ML/AI", seniority="Senior", top_k=25)
        self.assertTrue(result.rows)
        self.assertTrue(all(r["role_family"] == "ML/AI" and r["seniority"] == "Senior" for r in result.rows))

    def test_unknown_filter_and_empty_query_raise(self):
        with self.assertRaises(ValueError):
            self.search(role_family="Nope")
        with self.assertRaises(ValueError):
            self.search(seniority="Principal")
        with self.assertRaises(ValueError):
            self.search("   ")

    def test_top_k_is_clamped_to_settings(self):
        self.assertEqual(len(self.search("the", top_k=1).rows), 1)  # no keywords: filtered sample
        self.assertEqual(self.search(top_k=1000).params["@k"], SETTINGS["agent"]["SEARCH_MAX_K"])

    def test_no_match_gives_empty_rows_and_note(self):
        result = self.search("cobol mainframe")
        self.assertEqual(result.rows, [])
        self.assertIn("No matching postings", result.note)

    def test_stopword_query_ranks_by_month(self):
        result = self.search("the jobs", top_k=25)
        self.assertIn("no usable keywords", result.note)
        months = [r["posted_month"] for r in result.rows]
        self.assertEqual(months, sorted(months, reverse=True))

    def test_title_only_rows_are_flagged(self):
        result = self.search("intern")
        self.assertTrue(result.rows[0]["title_only"])
        self.assertIn("title only", result.note)

    def test_deterministic(self):
        self.assertEqual(ids(self.search("python")), ids(self.search("python")))


class HelpersTest(unittest.TestCase):
    def test_remote_value(self):
        self.assertIsNone(remote_value("Any"))
        self.assertIs(remote_value("Remote only"), True)
        self.assertIs(remote_value("Not remote"), False)

    def test_top_k_bounds_from_settings(self):
        self.assertEqual(top_k_bounds(SETTINGS),
                         (SETTINGS["agent"]["SEARCH_TOP_K"], SETTINGS["agent"]["SEARCH_MAX_K"]))

    def test_keyword_score_weights_title(self):
        doc = {"title": "Agent engineer", "description_text": "agent"}
        self.assertEqual(keyword_score(doc, ["agent"]), 3)
        self.assertEqual(keyword_score({"title": None, "description_text": None}, ["agent"]), 0)

    def test_results_table(self):
        rows = sample_search(DOCS, SETTINGS, "python", top_k=25).rows
        table = results_table(rows)
        self.assertEqual(list(table["Rank"]), list(range(1, len(rows) + 1)))
        self.assertIn("Score", table.columns)
        live_like = [{k: v for k, v in r.items() if k != "score"} for r in rows]
        self.assertNotIn("Score", results_table(live_like).columns)
        self.assertEqual(len(results_table([])), 0)

    def test_card_caption(self):
        row = {"company_name": "Example", "locations": ["A", "B"], "remote": None, "seniority": "Mid",
               "role_family": "Data", "posted_month": "2026-01", "title_only": True}
        caption = card_caption(row, 2)
        for part in ("#2", "Example", "A | B", "Not stated", "posted 2026-01", "title only"):
            self.assertIn(part, caption)
        self.assertNotIn("other location", caption)
        copies = {**row, "copy_count": 2, "copy_locations": ["A", "C"]}
        self.assertIn("A | B · +1 other location ·", card_caption(copies, 2))

    def test_location_copies_show_as_other_locations(self):
        doc = by_id("greenhouse:examplerobotics:1001")
        self.assertEqual(other_locations(doc), ["New York, NY", "Seattle, WA"])
        self.assertEqual(other_locations({"locations": ["A"]}), [])
        rows = sample_search(DOCS, SETTINGS, doc["title"], active_only=False).rows
        row = next(r for r in rows if r["job_id"] == doc["job_id"])
        self.assertEqual(row["copy_locations"], ["New York, NY", "Seattle, WA"])  # projected like live
        table = results_table([row])
        self.assertEqual(table.loc[0, "Other locations"], "New York, NY | Seattle, WA")
        no_copies = [r for r in rows if not r.get("copy_locations")]
        self.assertNotIn("Other locations", results_table(no_copies).columns)


class PageSmokeTest(unittest.TestCase):
    """Headless run of the page in sample mode; backends are never built."""

    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.at = AppTest.from_file(str(PAGE), default_timeout=30)

    def run_search(self, query):
        self.at.run()
        self.at.text_input(key="search_query").input(query)
        self.at.button[0].click().run()
        return self.at

    def test_sample_search_renders_results(self):
        with mock.patch("app.state._backends", side_effect=AssertionError("no backends in sample mode")):
            at = self.run_search("llm agents")
        self.assertFalse(at.exception)
        self.assertTrue(any("Sample data" in i.value for i in at.info))
        self.assertTrue(any("Sample stand-in" in c.value for c in at.caption))
        self.assertTrue(at.expander)  # evidence block

    def test_empty_state(self):
        with mock.patch("app.state._backends", side_effect=AssertionError("no backends in sample mode")):
            at = self.run_search("cobol mainframe")
        self.assertFalse(at.exception)
        self.assertTrue(any("No postings match" in i.value for i in at.info))

    def test_live_mode_without_backends_shows_notice(self):
        from app.agent import Backends
        with mock.patch("app.state._backends", return_value=Backends()):
            self.at.run()
            self.at.sidebar.radio(key="search_mode").set_value("Live jobs container").run()
            self.at.text_input(key="search_query").input("python")
            self.at.button[0].click().run()
        self.assertFalse(self.at.exception)
        self.assertTrue(any("not loaded yet" in i.value for i in self.at.info))


    def test_reruns_render_the_kept_result_without_searching_again(self):
        from ai_services.tool_result import ToolResult
        from app.agent import Backends
        live = ToolResult("hybrid_search", [{"job_id": "j1", "title": "Agent engineer", "apply_url": None}],
                          "SELECT ...", {"@k": 10}, ru=7.0)
        calls = []

        def fake_search(jobs, openai, settings, **kwargs):
            calls.append(kwargs)
            return live

        for patcher in (mock.patch("app.state._backends", return_value=Backends(jobs=object(), openai=object())),
                        mock.patch("ai_services.search.hybrid_search", fake_search)):
            patcher.start()
            self.addCleanup(patcher.stop)
        at = self.at.run()
        at.sidebar.radio(key="search_mode").set_value("Live jobs container").run()
        at.text_input(key="search_query").input("agents")
        at.button[0].click().run()
        self.assertEqual(len(calls), 1)
        at.toggle(key="search_table_view").set_value(True).run()
        self.assertEqual(len(calls), 1)  # table view: no new embedding call or RU
        self.assertEqual(len(at.dataframe), 1)
        at.button[0].click().run()  # an explicit submit searches again
        self.assertEqual(len(calls), 2)
        at.sidebar.radio(key="search_mode").set_value("Sample jobs").run()  # mode change: new search
        at.sidebar.radio(key="search_mode").set_value("Live jobs container").run()
        self.assertEqual(len(calls), 3)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
