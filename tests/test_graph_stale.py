"""Tests for etl.graph_stale: describe queries, rows and the Markdown list, with a fake Gremlin client.

Run: python -m unittest discover tests
"""

import unittest

from etl import graph_stale


class _Future:
    def __init__(self, items):
        self._items = items

    def result(self):
        return self._items


class _ResultSet:
    def __init__(self, items):
        self._items = items
        self.status_attributes = {"x-ms-total-request-charge": 3.0}

    def all(self):
        return _Future(self._items)


class FakeGremlin:
    """Answers describe queries from a dict of vertices by encoded id."""

    def __init__(self, vertices):
        self.vertices = vertices
        self.queries = []

    def submit(self, query, bindings):
        self.queries.append((query, bindings))
        return _ResultSet([self.vertices[i] for i in bindings.values() if i in self.vertices])


class DescribeQueriesTest(unittest.TestCase):
    def test_binds_ids_in_batches(self):
        queries = graph_stale.describe_queries(["a", "b", "c"], batch=2)
        self.assertEqual(len(queries), 2)
        self.assertTrue(queries[0][0].startswith("g.V(id0, id1).project("))
        self.assertEqual(queries[0][1], {"id0": "a", "id1": "b"})
        self.assertEqual(queries[1][1], {"id0": "c"})

    def test_no_ids_no_queries(self):
        self.assertEqual(graph_stale.describe_queries([], batch=100), [])


class DescribeTest(unittest.TestCase):
    def test_rows_sorted_with_missing_ids_kept(self):
        gremlin = FakeGremlin({
            "c2": {"id": "c2", "label": "Company", "key": ["workday:vst"], "name": ["VST"]},
            "c1": {"id": "c1", "label": "Company", "key": ["workday:fenwick"], "name": ["Fenwick"]},
            "s1": {"id": "s1", "label": "Skill", "key": ["skill:x"], "name": []},
        })
        rows, ru = graph_stale.describe(gremlin, ["c2", "c1", "s1", "gone"], batch=2)
        self.assertEqual([r["id"] for r in rows], ["gone", "c1", "c2", "s1"])
        self.assertEqual(rows[1], {"id": "c1", "label": "Company", "key": "workday:fenwick", "name": "Fenwick"})
        self.assertIsNone(rows[3]["name"])  # property missing: empty fold
        self.assertIsNone(rows[0]["label"])  # dropped between listing and describing
        self.assertEqual(ru, 6.0)  # two batches, 3 RU each


class MarkdownTest(unittest.TestCase):
    def test_none_stale(self):
        text = graph_stale.markdown({"Company": [], "Skill": []}, [])
        self.assertIn("### Stale graph vertices (0)", text)
        self.assertIn("None", text)

    def test_lists_names_and_nonzero_counts(self):
        stale = {"Company": ["c1", "c2"], "Role": [], "Skill": ["s1"]}
        rows = [
            {"id": "c1", "label": "Company", "key": "workday:fenwick", "name": "Fenwick"},
            {"id": "c2", "label": "Company", "key": None, "name": None},
            {"id": "s1", "label": "Skill", "key": "skill:x", "name": "X"},
        ]
        text = graph_stale.markdown(stale, rows)
        self.assertIn("### Stale graph vertices (3)", text)
        self.assertIn("Company 2, Skill 1.", text)
        self.assertNotIn("Role", text)
        self.assertIn("- Company: **Fenwick** (`workday:fenwick`)", text)
        self.assertIn("- Company: **(no name)** (`c2`)", text)


if __name__ == "__main__":
    unittest.main()
