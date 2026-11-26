"""Tests for the Skill graph page and app.views.graph_data. Run: python -m unittest discover tests

No network: the sample graph is a local fixture and the live mode uses a fake Gremlin client.
"""

import json
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from ai_services.tool_result import ToolResult
from app.views import graph_data
from etl.common import load_settings
from graph import analytics

PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "skill_graph.py"
SETTINGS = load_settings()
AI = ["skill:llm", "skill:rag", "skill:langgraph", "skill:mcp", "skill:ai_agents", "skill:vector_database"]
BACKEND = ["skill:java", "skill:spring", "skill:kafka", "skill:postgresql", "skill:python", "skill:docker"]


class _ResultSet:
    def __init__(self, items):
        self._items = items
        self.status_attributes = {"x-ms-total-request-charge": 4.2}

    def all(self):
        result = mock.Mock()
        result.result.return_value = self._items
        return result


class FakeGremlin:
    """Returns the same rows for every query and records the calls."""

    def __init__(self, items=None):
        self.items, self.calls = items or [], []

    def submit(self, query, bindings):
        self.calls.append((query, bindings))
        return _ResultSet(self.items)


class SampleGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vertices, cls.edges = graph_data.load_sample_graph()
        cls.metrics = graph_data.compute_metrics(cls.vertices, cls.edges, graph_data.sample_settings(SETTINGS))
        cls.names = graph_data.skill_names(cls.vertices)

    def test_fixture_is_labelled_and_follows_contract(self):
        data = json.loads(graph_data.SAMPLE_GRAPH.read_text(encoding="utf-8"))
        self.assertIn("hand-written", data["_note"].lower())
        self.assertTrue({"id", "label", "name", "is_ai_skill"} <= set(self.vertices.columns))
        self.assertTrue({"label", "out_id", "in_id", "period", "count", "lift"} <= set(self.edges.columns))
        self.assertEqual(graph_data.periods(self.metrics), ["2024", "2026"])

    def test_ai_skills_merge_with_backend_in_2026(self):
        shift = analytics.community_shift(self.metrics, "skill:llm", "2024", "2026")
        self.assertEqual(shift["community_a"], "skill:llm")
        self.assertEqual(sorted(shift["non_ai_joined"]), sorted(BACKEND))

    def test_community_table(self):
        y24 = graph_data.community_table(self.metrics, "2024", self.names)
        self.assertEqual(list(y24.columns), ["community", "size", "ai_skills", "ai_share", "members"])
        ai_row = y24[y24["community"] == "LLMs"].iloc[0]
        self.assertEqual((ai_row["size"], ai_row["ai_share"]), (6, 1.0))
        y26 = graph_data.community_table(self.metrics, "2026", self.names)
        top = y26.iloc[0]
        self.assertEqual((top["size"], top["ai_share"]), (12, 0.5))
        self.assertIn("Java", top["members"])

    def test_shift_frame(self):
        shift = analytics.community_shift(self.metrics, "skill:llm", "2023", "2026")
        frame = graph_data.shift_frame(shift, self.names)
        self.assertEqual(frame.loc["community", "2023"], "no community")
        self.assertEqual(frame.loc["community", "2026"], "Python")

    def test_network_frames(self):
        nodes, lines = graph_data.network_frames(self.vertices, self.edges, self.metrics, "2026", seed=1)
        self.assertEqual(len(nodes), 14)
        self.assertTrue(lines[["x", "y", "x2", "y2"]].notna().all().all())
        again, _ = graph_data.network_frames(self.vertices, self.edges, self.metrics, "2026", seed=1)
        pd.testing.assert_frame_equal(nodes, again)
        graph_data.network_chart(nodes, lines).to_dict()  # builds a valid Vega-Lite spec

    def test_network_frames_max_edges_and_empty_year(self):
        nodes, lines = graph_data.network_frames(self.vertices, self.edges, self.metrics, "2024", max_edges=1)
        self.assertEqual((len(nodes), len(lines)), (2, 1))
        nodes, lines = graph_data.network_frames(self.vertices, self.edges, self.metrics, "2023")
        self.assertTrue(nodes.empty and lines.empty)


class ResultHelpersTest(unittest.TestCase):
    def test_clamp_top_n(self):
        max_n = SETTINGS["agent"]["GRAPH_MAX_N"]
        self.assertEqual(graph_data.clamp_top_n(1000, SETTINGS), max_n)
        self.assertEqual(graph_data.clamp_top_n(0, SETTINGS), 1)

    def test_bridge_frame_and_chart(self):
        result = ToolResult("bridge_skills", [{
            "skill_id": "skill:python", "name": "Python", "is_ai_skill": False, "score": 2,
            "lift_to_source": 1.4, "path_lift": 1.4,
            "example_targets": [{"skill_id": "skill:rag", "name": "RAG", "lift": 2.1}]}], "g.V()")
        frame = graph_data.result_frame(result)
        self.assertEqual(frame.loc[0, "example_targets"], "RAG (2.1)")
        self.assertIsNotNone(graph_data.bar_chart(result))

    def test_empty_result_has_no_chart(self):
        result = ToolResult("co_occurring_skills", [], "g.V()", note="no CO_OCCURS_WITH edges")
        self.assertTrue(graph_data.is_empty(result))
        self.assertIsNone(graph_data.bar_chart(result))

    def test_missing_exchange_files(self):
        settings = {**SETTINGS, "paths": {**SETTINGS["paths"], "exchange_dir": "data/does_not_exist"}}
        self.assertIsNone(graph_data.load_exchange_graph(settings))


class GraphPageTest(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.at = AppTest.from_file(str(PAGE), default_timeout=60)

    def _live(self, backends):
        """Run the page in live mode; the patches stay active until the test ends (later clicks rerun it)."""
        from app.agent import Backends
        for patcher in (mock.patch("app.state._backends", return_value=Backends(**backends)),
                        mock.patch.object(graph_data, "load_exchange_graph", return_value=None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.at.run()
        self.at.sidebar.radio(key="graph_mode").set_value("Live graph").run()
        return self.at

    def test_sample_keeps_its_own_resolution(self):
        settings = graph_data.sample_settings(SETTINGS)
        self.assertEqual(settings["graph"]["LOUVAIN_RESOLUTION"], graph_data.SAMPLE_RESOLUTION)
        self.assertEqual(settings["graph"]["LOUVAIN_SEED"], SETTINGS["graph"]["LOUVAIN_SEED"])
        self.assertIsNot(settings["graph"], SETTINGS["graph"])  # the shared settings are not changed

    def test_sample_mode_renders_without_backends(self):
        with mock.patch("app.state._backends", side_effect=AssertionError("no backends in sample mode")):
            self.at.run()
        self.assertFalse(self.at.exception)
        self.assertTrue(any("Sample data" in i.value for i in self.at.info))
        self.assertTrue(self.at.dataframe)  # community table
        self.assertEqual(len(self.at.get("vega_lite_chart")), 1)  # network drawing

    def test_live_mode_without_gremlin_shows_notice(self):
        at = self._live({})
        self.assertFalse(at.exception)
        self.assertTrue(any("not connected" in i.value for i in at.info))

    def test_live_mode_empty_graph_shows_no_data(self):
        gremlin = FakeGremlin([])
        at = self._live({"gremlin": gremlin})
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(gremlin.calls), 1)
        self.assertTrue(any("No data loaded yet" in i.value for i in at.info))

    def test_live_mode_rows_and_unknown_skill(self):
        gremlin = FakeGremlin([{"skill_id": "skill:python", "name": "Python", "is_ai_skill": False,
                                "count": 10.0, "lift": 1.5, "job_count": 10.0}])
        at = self._live({"gremlin": gremlin})
        at.button[0].click().run()  # skills for a role
        self.assertFalse(at.exception)
        self.assertEqual(gremlin.calls[0][1]["rid"], "role:Backend")
        self.assertEqual(len(at.get("vega_lite_chart")), 2)  # bar chart + sample network
        at.selectbox(key="co_skill").set_value("skill:python")
        at.button[1].click().run()  # co-occurring skills
        self.assertFalse(at.exception)
        self.assertEqual(gremlin.calls[1][1]["sid"], "skill:python")

    def test_menus_list_aliases(self):
        """Typing into the menu filters on these labels. AppTest cannot type a new option, so text
        typed and committed with Enter (resolved on Run by app.names) is covered by the names tests."""
        gremlin = FakeGremlin([])
        at = self._live({"gremlin": gremlin})
        menu = at.selectbox(key="co_skill")
        self.assertEqual(menu.value, "skill:java")
        self.assertIn("Kubernetes · k8s", menu.options)  # typing "k8s" filters to it
        self.assertNotIn("Any AI skill", at.selectbox(key="bridge_category").options)
        menu.set_value("skill:kubernetes")
        at.button[1].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(gremlin.calls[-1][1]["sid"], "skill:kubernetes")

    def test_new_exchange_export_refreshes_the_cache(self):
        import os
        import tempfile
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp = Path(tmp_dir.name)
        paths = (tmp / "vertices.parquet", tmp / "edges.parquet")
        for path in paths:
            path.write_bytes(b"")
        loads = []

        def fake_load(settings):
            loads.append(1)
            return graph_data.load_sample_graph()

        from app.agent import Backends
        for patcher in (mock.patch("app.state._backends", return_value=Backends()),
                        mock.patch.object(graph_data, "exchange_graph_paths", return_value=paths),
                        mock.patch.object(graph_data, "load_exchange_graph", fake_load)):
            patcher.start()
            self.addCleanup(patcher.stop)
        at = self.at.run()
        at.sidebar.radio(key="graph_mode").set_value("Live graph").run()
        at.run()
        self.assertEqual(len(loads), 1)  # same files: cached
        newer = paths[0].stat().st_mtime + 60
        for path in paths:
            os.utime(path, (newer, newer))
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(loads), 2)  # new mtimes: recomputed


if __name__ == "__main__":
    unittest.main()
