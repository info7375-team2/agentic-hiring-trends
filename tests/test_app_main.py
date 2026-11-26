"""Smoke test of the whole Streamlit app through app/main.py: every page renders with sample data.

No network: `app.state._backends` is replaced with fixture-only Backends.
"""

import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from ai_services.trends import FixtureContainer
from app.agent import Backends

MAIN = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
PAGES = ["pages/dashboard.py", "pages/search.py", "pages/chat.py", "pages/skill_graph.py"]


class MainAppTest(unittest.TestCase):
    def setUp(self):
        fixture = FixtureContainer()
        backends = Backends(skill_trends=fixture, category_trends=fixture, trends_are_fixture=True)
        patcher = mock.patch("app.state._backends", return_value=backends)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_trend_toggle_is_drawn_by_main(self):
        at = AppTest.from_file(MAIN, default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertEqual([t.key for t in at.sidebar.toggle], ["live_trends"])

    def test_every_page_renders(self):
        # AppTest lists only the page's own elements after switch_page, so the toggle is checked above.
        at = AppTest.from_file(MAIN, default_timeout=60).run()
        for page in PAGES:
            with self.subTest(page=page):
                at.switch_page(page).run()
                self.assertFalse(at.exception, [e.value for e in at.exception])


class PageSwitchTest(unittest.TestCase):
    """Choices and results survive a switch to another page and back (widget state does not)."""

    def setUp(self):
        fixture = FixtureContainer()
        backends = Backends(skill_trends=fixture, category_trends=fixture, trends_are_fixture=True)
        patcher = mock.patch("app.state._backends", return_value=backends)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.at = AppTest.from_file(MAIN, default_timeout=60).run()

    def away_and_back(self, page):
        self.at.switch_page("pages/dashboard.py").run()
        self.at.switch_page(page).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        return self.at

    def test_search_query_filters_and_results_survive(self):
        at = self.at.switch_page("pages/search.py").run()
        at.text_input(key="search_query").input("engineer")
        at.selectbox(key="search_remote").set_value("Remote only")
        at.button[0].click().run()
        at.toggle(key="search_table_view").set_value(True).run()
        before = at.dataframe[0].value
        at = self.away_and_back("pages/search.py")
        self.assertFalse(at.warning, [w.value for w in at.warning])
        self.assertEqual(at.text_input(key="search_query").value, "engineer")
        self.assertEqual(at.selectbox(key="search_remote").value, "Remote only")
        self.assertTrue(at.toggle(key="search_table_view").value)
        self.assertTrue(before.equals(at.dataframe[0].value))
        self.assertTrue(any("Sample stand-in" in c.value for c in at.caption))

    def test_search_mode_survives(self):
        at = self.at.switch_page("pages/search.py").run()
        at.sidebar.radio(key="search_mode").set_value("Live jobs container").run()
        at = self.away_and_back("pages/search.py")
        self.assertEqual(at.sidebar.radio(key="search_mode").value, "Live jobs container")

    def test_graph_mode_and_tab_result_survive(self):
        from ai_services.tool_result import ToolResult
        result = ToolResult("co_occurring_skills", [{"skill_id": "skill:python", "name": "Python",
                                                     "is_ai_skill": False, "count": 3.0, "lift": 1.2}], "g.V()")
        with mock.patch("graph.queries.co_occurring_skills", return_value=result), \
                mock.patch("app.state._backends", return_value=Backends(gremlin=object())):
            at = self.at.switch_page("pages/skill_graph.py").run()
            at.sidebar.radio(key="graph_mode").set_value("Live graph").run()
            at.selectbox(key="co_skill").set_value("skill:python")
            at.selectbox(key="co_year").set_value("2024")
            at.button[1].click().run()
            at = self.away_and_back("pages/skill_graph.py")
        self.assertEqual(at.sidebar.radio(key="graph_mode").value, "Live graph")
        self.assertEqual(at.selectbox(key="co_skill").value, "skill:python")
        self.assertEqual(at.selectbox(key="co_year").value, "2024")
        self.assertTrue(any("co_occurring_skills" in e.label for e in at.expander))


class BackendCacheTest(unittest.TestCase):
    """app.state builds the OpenAI, jobs and Gremlin clients once and only swaps the trend containers."""

    def setUp(self):
        from app import state
        self.state = state
        for cached in (state._base_backends, state._live_trend_containers):
            cached.clear()
            self.addCleanup(cached.clear)

    def test_clients_are_built_once_for_both_modes(self):
        base = Backends(openai="openai", jobs="jobs", gremlin="gremlin", skill_trends="fx", category_trends="fx",
                        trends_are_fixture=True)
        with mock.patch.object(Backends, "from_settings", return_value=base) as build, \
                mock.patch("ai_services.cosmos.get_container", side_effect=lambda s, name: f"live:{name}") as get:
            sample = self.state._backends(False)
            live = self.state._backends(True)
            again = self.state._backends(True)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(get.call_count, 2)  # skill_trends and category_trends, once
        self.assertIs(sample, base)
        self.assertEqual((live.openai, live.jobs, live.gremlin), ("openai", "jobs", "gremlin"))
        self.assertEqual((live.skill_trends, live.category_trends), ("live:skill_trends", "live:category_trends"))
        self.assertFalse(live.trends_are_fixture)
        self.assertEqual(again, live)

    def test_live_container_that_cannot_be_built_is_none(self):
        with mock.patch.object(Backends, "from_settings", return_value=Backends(trends_are_fixture=True)), \
                mock.patch("ai_services.cosmos.get_container", side_effect=RuntimeError("no COSMOS_* keys")):
            live = self.state._backends(True)
        self.assertIsNone(live.skill_trends)
        self.assertIsNone(live.category_trends)


if __name__ == "__main__":
    unittest.main()
