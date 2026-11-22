"""Tests for the trend dashboard: data shaping (app/views/dashboard_data.py) and a headless page run.

No network: the page test replaces `app.state._backends` with fixture-only Backends.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import altair as alt

from ai_services.trends import FixtureContainer
from app import names
from app.agent import Backends
from app.views import dashboard_data as dd
from etl.common import load_settings

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "app" / "pages" / "dashboard.py"


class DashboardDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings()
        cls.fixture = FixtureContainer()
        cls.labels = dd.subject_labels(names.load_taxonomy())

    def fetch(self, subjects, **kwargs):
        args = {"period_type": "month", "since": None, "until": None, "segment": dd.ALL_SEGMENT, **kwargs}
        return dd.fetch_trends(self.fixture, self.fixture, self.settings, subjects, self.labels, **args)

    def test_labels_cover_categories_and_skills(self) -> None:
        self.assertEqual(self.labels["cat:agentic_ai"], "Category: Agentic AI")
        self.assertTrue(self.labels["skill:java"].startswith("Skill: "))
        self.assertLess(list(self.labels).index("cat:agentic_ai"), list(self.labels).index("skill:java"))

    def test_defaults_come_from_the_sample(self) -> None:
        available = dd.fixture_subjects(self.fixture)
        self.assertIn("skill:mcp", available)
        defaults = dd.default_subjects(list(self.labels), available)
        self.assertEqual(defaults, ["cat:ai_any", "cat:agentic_ai", "skill:mcp", "skill:java"])
        self.assertEqual(self.labels["cat:ai_any"], "Category: Any AI skill")
        self.assertEqual(dd.default_subjects(["skill:go", "skill:rust"], ["skill:rust"]), ["skill:rust"])
        self.assertEqual(dd.fixture_subjects(object()), [])

    def test_segment_options_use_vocab(self) -> None:
        options = dd.segment_options(self.settings)
        self.assertEqual(options[0], ("all", "all"))
        self.assertIn(("role_family", "Backend"), options)
        self.assertIn(("seniority", "Entry"), options)
        self.assertEqual(dd.segment_label(("seniority", "Entry")), "Seniority: Entry")
        self.assertEqual(dd.segment_label(dd.ALL_SEGMENT), "All postings")

    def test_period_options_and_default_range(self) -> None:
        years = dd.period_options(self.settings, "year")
        self.assertEqual(years[0], str(self.settings["agent"]["FIRST_YEAR"]))
        months = dd.period_options(self.settings, "month")
        self.assertEqual(len(months), 12 * len(years))
        since, until = dd.default_range(self.settings, "month")
        self.assertEqual(since, str(self.settings["scope"]["initial_load"]["start_date"])[:7])
        self.assertEqual(until, months[-1])
        self.assertEqual(dd.default_range(self.settings, "year"), (years[0], years[-1]))
        with self.assertRaises(ValueError):
            dd.period_options(self.settings, "week")

    def test_frame_has_one_row_per_period_and_subject(self) -> None:
        trends = self.fetch(["skill:mcp", "cat:agentic_ai"])
        frame = dd.trends_frame(trends)
        self.assertEqual(list(frame.columns), dd.TABLE_COLUMNS)
        self.assertEqual(len(frame), 14)
        self.assertTrue((frame["ci_low_pct"] <= frame["prevalence_pct"]).all())
        self.assertTrue((frame["prevalence_pct"] <= frame["ci_high_pct"]).all())
        self.assertEqual(set(frame["subject"]), {self.labels["skill:mcp"], self.labels["cat:agentic_ai"]})

    def test_segment_and_range_are_passed_to_the_tool(self) -> None:
        [trend] = self.fetch(["skill:java"], period_type="year", since="2024", until="2025",
                             segment=("role_family", "Backend"))
        self.assertEqual([r["period"] for r in trend.result.rows], ["2024", "2025"])
        self.assertEqual(trend.result.params["@segment_value"], "Backend")

    def test_subject_without_documents_is_empty_not_an_error(self) -> None:
        trends = self.fetch(["skill:rust"])
        self.assertIsNone(trends[0].error)
        self.assertEqual(dd.empty_subjects(trends), [self.labels["skill:rust"]])
        self.assertIn("No trend documents", trends[0].result.note)
        self.assertTrue(dd.trends_frame(trends).empty)

    def test_value_error_is_kept_per_subject(self) -> None:
        trends = self.fetch(["bogus", "skill:mcp"])
        self.assertIn("subject_id must start", trends[0].error)
        self.assertIsNone(trends[0].result)
        self.assertEqual(trends[0].label, "bogus")
        self.assertIsNotNone(trends[1].result)
        bad = self.fetch(["skill:mcp"], since="2026")  # month period needs YYYY-MM
        self.assertIn("since must be YYYY-MM", bad[0].error)
        self.assertNotIn("Trend query failed", bad[0].error)  # ValueError text is kept as-is

    def test_other_errors_are_kept_per_subject(self) -> None:
        class Broken:
            def query_items(self, *args, **kwargs):
                raise RuntimeError("container not found")

        trends = dd.fetch_trends(Broken(), Broken(), self.settings, ["skill:mcp", "cat:agentic_ai"], self.labels,
                                 period_type="month", since=None, until=None, segment=dd.ALL_SEGMENT)
        for trend in trends:
            self.assertIsNone(trend.result)
            self.assertIn("Trend query failed: container not found", trend.error)
            self.assertIn("Live trend data", trend.error)

    def test_chart_is_a_band_and_a_line(self) -> None:
        frame = dd.trends_frame(self.fetch(["skill:mcp"]))
        chart = dd.trend_chart(frame, "month")
        self.assertIsInstance(chart, alt.LayerChart)
        spec = chart.to_dict()
        marks = [layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"]
                 for layer in spec["layer"]]
        self.assertEqual(marks, ["area", "line"])


class DashboardPageTest(unittest.TestCase):
    """Headless run of the page with fixture trends and no other backends (no network)."""

    def run_page(self, backends: Backends):
        from streamlit.testing.v1 import AppTest
        with mock.patch("app.state._backends", return_value=backends):
            at = AppTest.from_file(str(PAGE), default_timeout=30)
            at.run()
        return at

    def test_sample_page_renders(self) -> None:
        fixture = FixtureContainer()
        at = self.run_page(Backends(skill_trends=fixture, category_trends=fixture, trends_are_fixture=True))
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertTrue(any("Sample data" in i.value for i in at.info))
        self.assertEqual(len(at.dataframe), 1)
        self.assertEqual(len(at.expander), 4)  # one evidence block per default subject
        self.assertFalse(at.error)

    def test_unknown_name_and_year_view(self) -> None:
        fixture = FixtureContainer()
        backends = Backends(skill_trends=fixture, category_trends=fixture, trends_are_fixture=True)
        from streamlit.testing.v1 import AppTest
        with mock.patch("app.state._backends", return_value=backends):
            at = AppTest.from_file(str(PAGE), default_timeout=30)
            at.run()
            at.text_input[0].input("no such skill xyz").run()
            self.assertTrue(at.warning and "Unknown skill" in at.warning[0].value)
            at.radio[0].set_value("year").run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertEqual(len(at.dataframe), 1)

    def test_live_container_missing_shows_error_not_traceback(self) -> None:
        from azure.cosmos.exceptions import CosmosResourceNotFoundError

        class MissingContainer:
            def query_items(self, *args, **kwargs):
                raise CosmosResourceNotFoundError(message="Container not found")

        at = self.run_page(Backends(skill_trends=MissingContainer(), category_trends=MissingContainer(),
                                    trends_are_fixture=False))
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertTrue(at.error)
        self.assertTrue(all("Trend query failed" in e.value and "Live trend data" in e.value for e in at.error))

    def test_missing_backend_shows_info(self) -> None:
        at = self.run_page(Backends(trends_are_fixture=False))
        self.assertFalse(at.exception)
        self.assertTrue(any("not loaded yet" in i.value for i in at.info))
        self.assertEqual(len(at.dataframe), 0)


if __name__ == "__main__":
    unittest.main()
