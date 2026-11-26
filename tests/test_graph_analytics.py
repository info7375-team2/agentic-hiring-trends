"""Tests for graph.analytics on a hand-made co-occurrence graph. Run: python -m unittest discover tests"""

import unittest

import pandas as pd

from graph import analytics

AI = ["llm", "rag", "langgraph", "mcp"]
BACKEND = ["java", "spring", "kafka", "postgresql"]


def _vertices() -> pd.DataFrame:
    rows = [{"id": f"skill:{s}", "label": "Skill", "name": s, "is_ai_skill": s in AI} for s in AI + BACKEND]
    rows.append({"id": "skill:cobol", "label": "Skill", "name": "cobol", "is_ai_skill": False})  # never paired
    rows.append({"id": "cat:agentic_ai", "label": "SkillCategory", "name": "Agentic AI", "is_ai_skill": None})
    return pd.DataFrame(rows)


def _clique(skills: list[str], period: str, count: int, hub: str, hub_count: int) -> list[dict]:
    rows = []
    for i, a in enumerate(skills):
        for b in skills[i + 1:]:
            weight = hub_count if hub in (a, b) else count
            rows.append({"label": "CO_OCCURS_WITH", "out_id": f"skill:{a}", "in_id": f"skill:{b}",
                         "period": period, "count": weight, "lift": 2.0})
    return rows


def _edges() -> pd.DataFrame:
    rows = []
    # 2024: two separate clusters; llm and java are the hubs (heaviest edges).
    rows += _clique(AI, "2024", 10, "llm", 20)
    rows += _clique(BACKEND, "2024", 10, "java", 20)
    rows.append({"label": "CO_OCCURS_WITH", "out_id": "skill:llm", "in_id": "skill:java",
                 "period": "2024", "count": 1, "lift": 1.1})
    # 2026: same clusters plus strong AI-backend pairs, so they merge; java is paired with everyone.
    rows += _clique(AI, "2026", 10, "llm", 20)
    rows += _clique(BACKEND, "2026", 10, "java", 20)
    for ai in AI:
        for be in BACKEND:
            rows.append({"label": "CO_OCCURS_WITH", "out_id": f"skill:{ai}", "in_id": f"skill:{be}",
                         "period": "2026", "count": 30 if be == "java" else 12, "lift": 1.5})
    rows.append({"label": "BELONGS_TO", "out_id": "skill:llm", "in_id": "cat:agentic_ai",
                 "period": None, "count": None, "lift": None})
    return pd.DataFrame(rows)


class SkillMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = analytics.skill_metrics(_vertices(), _edges(), seed=7)

    def _row(self, skill: str, period: str) -> pd.Series:
        m = self.metrics
        return m[(m["skill_id"] == f"skill:{skill}") & (m["period"] == period)].iloc[0]

    def test_one_row_per_skill_and_period(self):
        self.assertEqual(sorted(self.metrics["period"].unique()), ["2024", "2026"])
        self.assertEqual(len(self.metrics), 2 * 9)  # 9 Skill vertices, the category is ignored

    def test_2024_has_two_clusters_labelled_by_hub(self):
        for s in AI:
            self.assertEqual(self._row(s, "2024")["community"], "skill:llm")
        for s in BACKEND:
            self.assertEqual(self._row(s, "2024")["community"], "skill:java")
        self.assertEqual(self._row("rag", "2024")["community_ai_share"], 1.0)

    def test_2026_clusters_merge(self):
        labels = {self._row(s, "2026")["community"] for s in AI + BACKEND}
        self.assertEqual(labels, {"skill:java"})
        self.assertEqual(self._row("llm", "2026")["community_size"], 8)
        self.assertEqual(self._row("llm", "2026")["community_ai_share"], 0.5)

    def test_isolated_skill_has_no_community(self):
        row = self._row("cobol", "2026")
        self.assertTrue(pd.isna(row["community"]))
        self.assertEqual(row["degree"], 0)
        self.assertEqual(row["centrality"], 0.0)

    def test_centrality_is_degree_share(self):
        # 2024: llm has 3 AI neighbours + java out of 8 other skills; mcp only 3.
        self.assertAlmostEqual(self._row("llm", "2024")["centrality"], 4 / 8)
        self.assertAlmostEqual(self._row("mcp", "2024")["centrality"], 3 / 8)
        self.assertGreater(self._row("java", "2026")["weighted_degree"], self._row("spring", "2026")["weighted_degree"])

    def test_deterministic_with_seed(self):
        again = analytics.skill_metrics(_vertices(), _edges(), seed=7)
        pd.testing.assert_frame_equal(self.metrics, again)

    def test_same_communities_under_any_hash_seed(self):
        """Louvain must not depend on set order, which changes with PYTHONHASHSEED per process.

        A ring of equal pairs has many equally good splits, and most skills are unpaired (as in
        the real years), the case where a NetworkX subgraph view iterates its nodes in set order.
        """
        import os
        import subprocess
        import sys
        from pathlib import Path
        script = (
            "import pandas as pd; from graph import analytics\n"
            "ids = [f'skill:s{i:02d}' for i in range(40)]\n"
            "v = pd.DataFrame({'id': ids, 'label': 'Skill', 'name': ids, 'is_ai_skill': False})\n"
            "e = pd.DataFrame([{'label': 'CO_OCCURS_WITH', 'out_id': ids[i], 'in_id': ids[(i + 1) % 16],\n"
            "                   'period': '2026', 'count': 5, 'lift': 1.0} for i in range(16)])\n"
            "print(analytics.skill_metrics(v, e, seed=7).to_json())\n")
        root = Path(__file__).resolve().parents[1]
        outputs = {subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, check=True,
                                  env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout
                   for seed in range(6)}
        self.assertEqual(len(outputs), 1)


class CompareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = analytics.skill_metrics(_vertices(), _edges(), seed=7)

    def test_summary_lists_ai_communities(self):
        summary = analytics.ai_community_summary(self.metrics)
        y24 = summary[summary["period"] == "2024"]
        self.assertEqual(list(y24["community"]), ["skill:llm"])
        self.assertEqual(y24.iloc[0]["non_ai_skills"], [])
        y26 = summary[summary["period"] == "2026"].iloc[0]
        self.assertEqual(y26["community"], "skill:java")
        self.assertEqual(y26["non_ai_skills"], [f"skill:{s}" for s in sorted(BACKEND)])

    def test_community_shift(self):
        shift = analytics.community_shift(self.metrics, "skill:llm", "2024", "2026")
        self.assertEqual((shift["community_a"], shift["community_b"]), ("skill:llm", "skill:java"))
        self.assertEqual(shift["non_ai_joined"], [f"skill:{s}" for s in sorted(BACKEND)])
        self.assertEqual(shift["left"], [])

    def test_community_shift_missing_year(self):
        shift = analytics.community_shift(self.metrics, "skill:llm", "2023", "2026")
        self.assertIsNone(shift["community_a"])
        self.assertEqual(shift["members_a"], [])


class MetricsQueriesTest(unittest.TestCase):
    def test_queries_and_bindings(self):
        metrics = pd.DataFrame([
            {"skill_id": "skill:c#", "period": "2026", "community": "skill:java", "centrality": 0.5},
            {"skill_id": "skill:cobol", "period": "2026", "community": None, "centrality": 0.0},
        ])
        (q1, b1), (q2, b2) = analytics.metrics_queries(metrics)
        self.assertEqual(q1, "g.V().has('pk', vid).hasId(vid).property(single, 'centrality_2026', centrality)"
                             ".property(single, 'community_2026', community)")
        self.assertEqual(b1, {"vid": "skill:c%23", "centrality": 0.5, "community": "skill:java"})
        self.assertTrue(q2.endswith(".properties('community_2026').drop()"))
        self.assertNotIn("community", b2)

    def test_rejects_non_year_period(self):
        metrics = pd.DataFrame([{"skill_id": "skill:x", "period": "2026') .drop(", "community": None,
                                 "centrality": 0.0}])
        with self.assertRaises(ValueError):
            analytics.metrics_queries(metrics)

    def test_settings_defaults(self):
        self.assertEqual(analytics.graph_settings({}), (42, 1.0))
        self.assertEqual(analytics.graph_settings({"graph": {"LOUVAIN_SEED": 1, "LOUVAIN_RESOLUTION": 0.5}}), (1, 0.5))


if __name__ == "__main__":
    unittest.main()
