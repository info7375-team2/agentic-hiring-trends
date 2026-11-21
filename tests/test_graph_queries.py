"""Tests for graph.queries with a fake Gremlin client. Run: python -m unittest discover tests"""

import unittest

from graph import queries

SETTINGS = {
    "agent": {"GRAPH_TOP_N": 15, "GRAPH_MAX_N": 50, "GRAPH_BRIDGE_FANOUT": 30,
              "FIRST_YEAR": 2023, "LAST_YEAR": 2026},
    "classify": {  # Backend has two rules, as in config/settings.yaml
        "role_family": [{"name": n} for n in ["ML/AI", "Data", "Backend", "DevOps/SRE/Platform", "Mobile",
                                              "Full-stack", "Frontend", "Backend"]],
        "default_role_family": "General SWE",
    },
}


class _Future:
    def __init__(self, items):
        self._items = items

    def result(self):
        return self._items


class _ResultSet:
    def __init__(self, items, ru):
        self._items = items
        self.status_attributes = {"x-ms-total-request-charge": ru}

    def all(self):
        return _Future(self._items)


class FakeGremlin:
    """Records each submit; returns GraphSON-v2-shaped rows (project() → dicts, sums as floats)."""

    def __init__(self, items=None, ru=12.5):
        self.items, self.ru, self.calls = items or [], ru, []

    def submit(self, query, bindings):
        self.calls.append((query, bindings))
        return _ResultSet(self.items, self.ru)


class SkillsForRoleTest(unittest.TestCase):
    def test_query_and_bindings_without_seniority(self):
        g = FakeGremlin([{"skill_id": "skill:python", "name": "Python", "is_ai_skill": False, "job_count": 6.0}])
        result = queries.skills_for_role(g, SETTINGS, "Backend", year="2026")
        query, bindings = g.calls[0]
        self.assertEqual(bindings, {"rid": "role:Backend", "period": "2026", "n": 15})
        self.assertIn("g.V().has('pk', rid).hasId(rid).outE('REQUIRES').has('period', period)", query)
        self.assertIn("group().by(inV()).by(values('job_count').sum())", query)
        self.assertNotIn("seniority", query)
        self.assertNotIn("is_ai_skill', true", query)
        self.assertEqual(result.rows, [{"skill_id": "skill:python", "name": "Python",
                                        "is_ai_skill": False, "job_count": 6}])
        self.assertIsInstance(result.rows[0]["job_count"], int)
        self.assertEqual((result.tool, result.query, result.params, result.ru, result.note),
                         ("skills_for_role", query, bindings, 12.5, None))

    def test_seniority_and_ai_only_filters(self):
        g = FakeGremlin()
        queries.skills_for_role(g, SETTINGS, "ML/AI", year="2025", seniority="Entry", ai_only=True, top_n=5)
        query, bindings = g.calls[0]
        self.assertIn(".has('seniority', seniority)", query)
        self.assertIn(".where(inV().has('is_ai_skill', true))", query)
        self.assertEqual(bindings, {"rid": "role:ML%2FAI", "period": "2025", "seniority": "Entry", "n": 5})

    def test_role_id_is_encoded(self):
        g = FakeGremlin()
        queries.skills_for_role(g, SETTINGS, "DevOps/SRE/Platform", year="2026")
        self.assertEqual(g.calls[0][1]["rid"], "role:DevOps%2FSRE%2FPlatform")

    def test_empty_result_note(self):
        result = queries.skills_for_role(FakeGremlin(), SETTINGS, "Backend", year="2026")
        self.assertEqual(result.rows, [])
        self.assertEqual(result.note, "no REQUIRES edges for role:Backend in 2026")
        result = queries.skills_for_role(FakeGremlin(), SETTINGS, "Backend", year="2026",
                                         seniority="Senior", ai_only=True)
        self.assertEqual(result.note, "no AI-skill REQUIRES edges for role:Backend at seniority Senior in 2026")

    def test_invalid_input(self):
        g = FakeGremlin()
        for kwargs in [{"role_family": "role:Backend", "year": "2026"},
                       {"role_family": "Backend", "year": "26"},
                       {"role_family": "Backend", "year": 2026},
                       {"role_family": "Backend", "year": "2026') .drop() //"},
                       {"role_family": "Backend", "year": "2019"},
                       {"role_family": "Backend", "year": "2027"},
                       {"role_family": "Backend", "year": "2026-10"},
                       {"role_family": "Backend", "year": "2026", "seniority": "Junior"},
                       {"role_family": "General", "year": "2026"}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                queries.skills_for_role(g, SETTINGS, **kwargs)
        self.assertEqual(g.calls, [])

    def test_vocab_values_accepted(self):
        for seniority in ("Unknown", "Staff+"):
            g = FakeGremlin()
            queries.skills_for_role(g, SETTINGS, "General SWE", year="2023", seniority=seniority)
            self.assertEqual(g.calls[0][1]["seniority"], seniority)


class TopNTest(unittest.TestCase):
    def test_clamped_to_range(self):
        for top_n, expected in [(None, 15), (0, 1), (-3, 1), (7, 7), (50, 50), (500, 50)]:
            with self.subTest(top_n=top_n):
                g = FakeGremlin()
                queries.co_occurring_skills(g, SETTINGS, "skill:java", year="2026", top_n=top_n)
                self.assertEqual(g.calls[0][1]["n"], expected)


class CoOccurringTest(unittest.TestCase):
    def test_query_bindings_and_rows(self):
        g = FakeGremlin([{"skill_id": "skill:spring", "name": "Spring", "is_ai_skill": False,
                          "count": 120, "lift": 3.21456}])
        result = queries.co_occurring_skills(g, SETTINGS, "skill:java", year="2026", top_n=3)
        query, bindings = g.calls[0]
        self.assertEqual(bindings, {"sid": "skill:java", "period": "2026", "n": 3})
        self.assertIn("bothE('CO_OCCURS_WITH').has('period', period)", query)
        self.assertIn(".order().by('lift', decr).by('count', decr).limit(n)", query)
        self.assertIn("otherV()", query)
        self.assertEqual(result.rows, [{"skill_id": "skill:spring", "name": "Spring", "is_ai_skill": False,
                                        "count": 120, "lift": 3.215}])
        self.assertIsNone(result.note)

    def test_encoded_key_is_decoded(self):
        g = FakeGremlin([{"skill_id": "skill:ci%2Fcd", "name": "CI/CD", "is_ai_skill": False,
                          "count": 1, "lift": 1.0}])
        result = queries.co_occurring_skills(g, SETTINGS, "skill:java", year="2026")
        self.assertEqual(result.rows[0]["skill_id"], "skill:ci/cd")

    def test_invalid_skill_and_empty_note(self):
        for bad in ["java", "skill:", "cat:java", None]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                queries.co_occurring_skills(FakeGremlin(), SETTINGS, bad, year="2026")
        result = queries.co_occurring_skills(FakeGremlin(), SETTINGS, "skill:java", year="2024")
        self.assertEqual(result.note, "no CO_OCCURS_WITH edges for skill:java in 2024")

    def test_ru_extraction(self):
        g = FakeGremlin(ru="25.91")
        self.assertEqual(queries.co_occurring_skills(g, SETTINGS, "skill:java", year="2026").ru, 25.91)


def _bridge(skill, lift, targets):
    return {"skill_id": f"skill:{skill}", "name": skill.title(), "is_ai_skill": False, "lift_to_source": lift,
            "targets": [{"skill_id": f"skill:{t}", "name": t.upper(), "lift": tl} for t, tl in targets]}


class BridgeTest(unittest.TestCase):
    def test_query_and_bindings(self):
        g = FakeGremlin()
        result = queries.bridge_skills(g, SETTINGS, "skill:react", "cat:rag_retrieval", year="2026", top_n=4)
        query, bindings = g.calls[0]
        self.assertEqual(bindings, {"sid": "skill:react", "cid": "cat:rag_retrieval",
                                    "period": "2026", "fanout": 30})  # GRAPH_BRIDGE_FANOUT, not GRAPH_MAX_N
        self.assertIn(".order().by('lift', decr).limit(fanout).as('e1')", query)
        self.assertIn(".otherV().not(hasId(sid)).not(out('BELONGS_TO').hasId(cid))", query)
        self.assertIn(".where(otherV().not(hasId(sid)).out('BELONGS_TO').hasId(cid))", query)
        self.assertEqual(query.count("has('period', period)"), 2)
        self.assertEqual(result.note, "no bridge skills from skill:react to cat:rag_retrieval in 2026")

    def test_both_hops_are_bounded(self):
        query, _ = queries.bridge_query("skill:react", "cat:rag_retrieval", "2026", 30)
        self.assertEqual(query.count(".order().by('lift', decr).limit(fanout)"), 2)
        hop2 = query[query.index(".by(bothE('CO_OCCURS_WITH')"):]
        # inside the per-X by() scope: limit the edges first, then keep only targets in the category
        self.assertLess(hop2.index(".limit(fanout)"), hop2.index(".where(otherV()"))
        self.assertTrue(hop2.endswith(".fold())"))

    def test_ranking_by_target_count_then_path_lift(self):
        items = [
            _bridge("typescript", 3.2, [("llm", 1.3)]),
            _bridge("python", 0.8, [("rag", 1.6), ("pinecone", 1.5), ("faiss", 1.4), ("weaviate", 1.2)]),
            _bridge("docker", 1.0, [("rag", 2.1)]),
            _bridge("css", 2.0, []),
        ]
        result = queries.bridge_skills(FakeGremlin(items), SETTINGS, "skill:react", "cat:rag_retrieval",
                                       year="2026")
        self.assertEqual([r["skill_id"] for r in result.rows], ["skill:python", "skill:typescript", "skill:docker"])
        top = result.rows[0]
        self.assertEqual((top["score"], top["lift_to_source"], top["path_lift"]), (4, 0.8, 0.8))
        self.assertEqual([t["skill_id"] for t in top["example_targets"]], ["skill:rag", "skill:pinecone", "skill:faiss"])
        self.assertEqual(result.rows[1]["path_lift"], 1.3)  # min(3.2, 1.3)
        self.assertIsNone(result.note)

    def test_top_n_applies_after_ranking(self):
        items = [_bridge(f"s{i}", 1.0, [("rag", 1.0)] * (i + 1)) for i in range(5)]
        result = queries.bridge_skills(FakeGremlin(items), SETTINGS, "skill:react", "cat:rag_retrieval",
                                       year="2026", top_n=2)
        self.assertEqual([r["skill_id"] for r in result.rows], ["skill:s4", "skill:s3"])

    def test_invalid_input(self):
        for skill, cat in [("react", "cat:rag"), ("skill:react", "rag_retrieval"), ("skill:react", "skill:rag")]:
            with self.subTest(skill=skill, cat=cat), self.assertRaises(ValueError):
                queries.bridge_skills(FakeGremlin(), SETTINGS, skill, cat, year="2026")
        with self.assertRaises(ValueError):
            queries.bridge_skills(FakeGremlin(), SETTINGS, "skill:react", "cat:rag", year="2022")


if __name__ == "__main__":
    unittest.main()
