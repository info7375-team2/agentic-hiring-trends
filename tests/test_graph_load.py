"""Tests for graph.load pruning, ordering and change detection with a fake Gremlin client.

Run: python -m unittest discover tests
"""

import tempfile
import threading
import unittest
from pathlib import Path

from gremlin_python.driver.protocol import GremlinServerError

from graph import load

VERTICES = [
    {"id": "skill:llm", "label": "Skill", "name": "LLM", "is_ai_skill": True},
    {"id": "skill:java", "label": "Skill", "name": "Java", "is_ai_skill": False},
    {"id": "cat:agentic_ai", "label": "SkillCategory", "name": "Agentic AI", "is_ai_skill": None},
]
EDGES = [
    {"label": "CO_OCCURS_WITH", "out_id": "skill:llm", "in_id": "skill:java", "period": "2026", "count": 9, "lift": 1.2},
    {"label": "BELONGS_TO", "out_id": "skill:llm", "in_id": "cat:agentic_ai", "period": None},
]
KEEP_CO = load.edge_id(EDGES[0])
KEEP_BT = load.edge_id(EDGES[1])


class _Future:
    def __init__(self, items):
        self._items = items

    def result(self):
        return self._items


class _ResultSet:
    def __init__(self, items):
        self._items = items
        self.status_attributes = {"x-ms-total-request-charge": 2.5}

    def all(self):
        return _Future(self._items)


class FakeGremlin:
    """Answers id listings from `existing`; records every query in order."""

    def __init__(self, edges=None, vertices=None):
        self.edges = edges or {}        # (label, period|None) -> ids in the graph
        self.vertices = vertices or {}  # label -> ids in the graph
        self.calls: list[tuple[str, dict]] = []
        self.fail_on: str | None = None  # query prefix that raises, to simulate a failed request
        self._lock = threading.Lock()

    def submit(self, query, bindings):
        with self._lock:
            self.calls.append((query, dict(bindings)))
        if query == load.LIST_EDGE_IDS:
            return _ResultSet(self.edges.get((bindings["lbl"], bindings["period"]), []))
        if query == load.LIST_EDGE_IDS_NO_PERIOD:
            return _ResultSet(self.edges.get((bindings["lbl"], None), []))
        if query == load.LIST_VERTEX_IDS:
            return _ResultSet(self.vertices.get(bindings["lbl"], []))
        if query == load.GRAPH_HAS_VERTICES:
            return _ResultSet([1 if self.vertices else 0])
        if self.fail_on and query.startswith(self.fail_on):
            raise RuntimeError("request failed")
        return _ResultSet([])

    def drops(self, kind):
        return [b for q, b in self.calls if q.startswith(f"g.{kind}(") and q.endswith(".drop()")]

    def dropped(self, kind):
        return sorted(v for b in self.drops(kind) for v in b.values())


def _fake():
    return FakeGremlin(
        edges={("CO_OCCURS_WITH", "2026"): [KEEP_CO, "old-2026"],
               ("CO_OCCURS_WITH", "2025"): ["old-2025"],  # group not in the file
               ("BELONGS_TO", None): [KEEP_BT, "old-bt"]},
        vertices={"Skill": ["skill:llm", "skill:java", "skill:gone"], "SkillCategory": ["cat:agentic_ai"],
                  "Company": ["greenhouse:x"]},  # label not in the file
    )


def _gremlin_error(cosmos_status, retry_after=None):
    attributes = {"x-ms-status-code": cosmos_status}
    if retry_after is not None:
        attributes["x-ms-retry-after-ms"] = retry_after
    return GremlinServerError({"code": 500, "message": "error", "attributes": attributes})


class Throttled:
    """Raises the given errors in turn, then answers."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def submit(self, query, bindings):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return _ResultSet(["ok"])


class RetryTest(unittest.TestCase):
    def test_429_is_retried_after_the_asked_wait(self):
        waits = []
        gremlin = Throttled(_gremlin_error(429, "00:00:00.0500000"), _gremlin_error("429", "120"))
        items, ru = load.fetch(gremlin, "g.V()", {}, sleep=waits.append)
        self.assertEqual((items, ru, gremlin.calls), (["ok"], 2.5, 3))
        self.assertEqual(waits, [0.05, 0.12])

    def test_backoff_without_retry_after_grows(self):
        waits = []
        load.fetch(Throttled(_gremlin_error(429), _gremlin_error(429), _gremlin_error(429)), "g.V()", {},
                   sleep=waits.append)
        self.assertEqual(len(waits), 3)
        self.assertTrue(waits[0] <= load.RETRY_BASE_SECONDS < waits[2] <= load.RETRY_CAP_SECONDS)

    def test_other_errors_and_too_many_retries_raise(self):
        with self.assertRaises(GremlinServerError):
            load.fetch(Throttled(_gremlin_error(400)), "g.V()", {}, sleep=lambda _: None)
        gremlin = Throttled(*[_gremlin_error(429, "1")] * (load.RETRY_MAX + 1))
        with self.assertRaises(GremlinServerError):
            load.fetch(gremlin, "g.V()", {}, sleep=lambda _: None)
        self.assertEqual(gremlin.calls, load.RETRY_MAX + 1)


class FailsOnCall(FakeGremlin):
    """Fails the `n`-th write (1-based); counts every write sent."""

    def __init__(self, n, **kwargs):
        super().__init__(**kwargs)
        self.n, self.writes = n, 0

    def submit(self, query, bindings):
        if query.startswith((load.UPSERT_VERTEX, load.UPSERT_EDGE)):
            with self._lock:
                self.writes += 1
                fail = self.writes == self.n
            if fail:
                raise RuntimeError("expired key")
        return super().submit(query, bindings)


class StopOnFailureTest(unittest.TestCase):
    def test_later_writes_are_never_sent(self):
        fake = FailsOnCall(2)
        queries = [load.vertex_query(dict(VERTICES[0], name=f"n{i}")) for i in range(50)]
        done = []
        with self.assertRaises(RuntimeError):
            load.run_all(fake, queries, workers=1, desc="test", on_done=done.append)
        self.assertEqual(fake.writes, 2)
        self.assertEqual(done, queries[:1])

    def test_parallel_run_stops_after_the_writes_in_flight(self):
        fake = FailsOnCall(3)
        queries = [load.vertex_query(dict(VERTICES[0], name=f"n{i}")) for i in range(500)]
        with self.assertRaises(RuntimeError):
            load.run_all(fake, queries, workers=4, desc="test")
        self.assertLess(fake.writes, 3 + 2 * 4)  # far fewer than 500

    def test_state_holds_only_the_writes_that_succeeded(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "load_state.parquet"
            fake = FailsOnCall(2, vertices={"Skill": ["skill:llm"]})
            with self.assertRaises(RuntimeError):
                load.load_records(fake, VERTICES, EDGES, {}, workers=1, metrics=False, state=state)
            self.assertEqual(load.read_state(state), {load.fingerprint(load.vertex_query(VERTICES[0]))})
            self.assertFalse(any(q.startswith(load.UPSERT_EDGE) for q, _ in fake.calls))


class EdgeGroupsTest(unittest.TestCase):
    def test_groups_by_label_and_period(self):
        groups = load.edge_groups(EDGES)
        self.assertEqual(groups, {("CO_OCCURS_WITH", "2026"): {KEEP_CO}, ("BELONGS_TO", None): {KEEP_BT}})

    def test_nan_period_is_no_period(self):
        row = dict(EDGES[1], period=float("nan"))
        self.assertIn(("BELONGS_TO", None), load.edge_groups([row]))


class DropQueriesTest(unittest.TestCase):
    def test_chunks_with_bindings(self):
        queries = load.drop_queries("E", ["a", "b", "c", "d", "e"], batch=2)
        self.assertEqual([q for q, _ in queries], ["g.E(id0, id1).drop()", "g.E(id0, id1).drop()", "g.E(id0).drop()"])
        self.assertEqual(queries[2][1], {"id0": "e"})

    def test_empty_and_bad_kind(self):
        self.assertEqual(load.drop_queries("V", [], batch=10), [])
        with self.assertRaises(ValueError):
            load.drop_queries("X", ["a"], batch=1)


class PruneTest(unittest.TestCase):
    def test_drops_stale_edges_of_groups_in_file_only(self):
        fake = _fake()
        load.load_records(fake, VERTICES, EDGES, {}, workers=2, prune_edges=True, metrics=False)
        self.assertEqual(fake.dropped("E"), ["old-2026", "old-bt"])
        self.assertNotIn("old-2025", fake.dropped("E"))
        listed = [b for q, b in fake.calls if q in (load.LIST_EDGE_IDS, load.LIST_EDGE_IDS_NO_PERIOD)]
        self.assertNotIn({"lbl": "CO_OCCURS_WITH", "period": "2025"}, listed)
        self.assertEqual(fake.drops("V"), [])  # vertices are only reported

    def test_vertex_report_and_explicit_drop(self):
        fake = _fake()
        stale, _ = load.stale_vertices(fake, VERTICES)
        self.assertEqual(stale, {"Skill": ["skill:gone"], "SkillCategory": []})
        load.load_records(fake, VERTICES, EDGES, {}, workers=1, prune_vertices=True, metrics=False)
        self.assertEqual(fake.dropped("V"), ["skill:gone"])
        self.assertEqual(fake.drops("E"), [])

    def test_dry_run_writes_nothing(self):
        fake = _fake()
        load.load_records(fake, VERTICES, EDGES, {}, prune_edges=True, prune_vertices=True, dry_run=True)
        writes = [q for q, _ in fake.calls if q not in (load.LIST_EDGE_IDS, load.LIST_EDGE_IDS_NO_PERIOD,
                                                         load.LIST_VERTEX_IDS)]
        self.assertEqual(writes, [])

    def test_chunking_uses_drop_batch_setting(self):
        fake = FakeGremlin(edges={("CO_OCCURS_WITH", "2026"): [KEEP_CO] + [f"old{i}" for i in range(5)]})
        load.load_records(fake, VERTICES, EDGES[:1], {"graph": {"DROP_BATCH": 2}}, workers=1,
                          prune_edges=True, metrics=False)
        self.assertEqual([len(b) for b in fake.drops("E")], [2, 2, 1])

    def test_prune_runs_after_upserts_and_metrics(self):
        fake = _fake()
        load.load_records(fake, VERTICES, EDGES, {}, workers=1, prune_edges=True)
        kinds = []
        for query, _ in fake.calls:
            kind = ("vertex" if query.startswith(load.UPSERT_VERTEX) else
                    "edge" if query.startswith(load.UPSERT_EDGE) else
                    "metric" if "centrality_" in query else
                    "list" if query.startswith(("g.E().hasLabel", "g.V().hasLabel")) else "drop")
            if not kinds or kinds[-1] != kind:
                kinds.append(kind)
        self.assertEqual(kinds, ["vertex", "edge", "metric", "list", "drop"])

    def test_metrics_skip_non_year_periods(self):
        fake = _fake()
        monthly = [dict(EDGES[0], period="2026-10"), EDGES[1]]
        load.load_records(fake, VERTICES, monthly, {}, workers=1)
        self.assertFalse(any("centrality_" in q for q, _ in fake.calls))

    def test_no_prune_by_default(self):
        fake = _fake()
        load.load_records(fake, VERTICES, EDGES, {}, workers=1, metrics=False)
        self.assertFalse(any(q.startswith(("g.E().hasLabel", "g.V().hasLabel")) for q, _ in fake.calls))

    def test_dangling_edge_fails_before_any_call(self):
        fake = _fake()
        bad = EDGES + [dict(EDGES[0], in_id="skill:missing")]
        with self.assertRaises(ValueError):
            load.load_records(fake, VERTICES, bad, {}, prune_edges=True)
        self.assertEqual(fake.calls, [])


class ChangeDetectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "state" / "load_state.parquet"

    def run_load(self, fake, edges=EDGES, **options):
        load.load_records(fake, VERTICES, edges, {}, workers=1, state=self.state, **options)
        return [q for q, _ in fake.calls if q.startswith((load.UPSERT_VERTEX, load.UPSERT_EDGE)) or "centrality_" in q]

    def test_first_run_sends_everything_and_saves_state(self):
        writes = self.run_load(_fake())
        self.assertEqual(len([q for q in writes if q.startswith(load.UPSERT_VERTEX)]), 3)
        self.assertEqual(len([q for q in writes if q.startswith(load.UPSERT_EDGE)]), 2)
        self.assertTrue(any("centrality_" in q for q in writes))
        self.assertTrue(self.state.exists())

    def test_unchanged_rerun_sends_nothing(self):
        self.run_load(_fake())
        self.assertEqual(self.run_load(_fake()), [])

    def test_only_changed_edge_is_sent(self):
        self.run_load(_fake(), metrics=False)
        fake = _fake()
        changed = [dict(EDGES[0], count=10), EDGES[1]]
        self.run_load(fake, edges=changed, metrics=False)
        sent = [b for q, b in fake.calls if q.startswith((load.UPSERT_VERTEX, load.UPSERT_EDGE))]
        self.assertEqual([(b["eid"], b["p_count"]) for b in sent], [(KEEP_CO, 10)])

    def test_state_is_the_latest_file(self):
        self.run_load(_fake(), metrics=False)
        self.run_load(_fake(), edges=[dict(EDGES[0], count=10), EDGES[1]], metrics=False)
        fake = _fake()  # back to the first values: they differ from the last load, so they are sent
        self.run_load(fake, metrics=False)
        self.assertEqual([b["eid"] for q, b in fake.calls if q.startswith(load.UPSERT_EDGE)], [KEEP_CO])

    def test_empty_graph_or_full_ignores_state(self):
        self.run_load(_fake(), metrics=False)
        self.assertEqual(len(self.run_load(FakeGremlin(), metrics=False)), 5)  # graph has no vertices
        self.assertEqual(len(self.run_load(_fake(), metrics=False, full=True)), 5)

    def test_dry_run_writes_no_state(self):
        self.run_load(_fake(), dry_run=True, metrics=False)
        self.assertFalse(self.state.exists())

    def test_failed_run_keeps_its_progress(self):
        fake = _fake()
        fake.fail_on = load.UPSERT_EDGE
        with self.assertRaises(RuntimeError):
            self.run_load(fake, metrics=False)
        self.assertEqual(len(load.read_state(self.state)), 3)  # the three vertices were written
        writes = self.run_load(_fake(), metrics=False)
        self.assertEqual([q.startswith(load.UPSERT_EDGE) for q in writes], [True, True])  # only the edges again

    def test_failed_write_is_not_in_the_state(self):
        self.run_load(_fake(), metrics=False)
        fake = _fake()
        fake.fail_on = load.UPSERT_EDGE
        changed = [dict(EDGES[0], count=10), EDGES[1]]
        with self.assertRaises(RuntimeError):
            self.run_load(fake, edges=changed, metrics=False)
        state = load.read_state(self.state)
        self.assertNotIn(load.fingerprint(load.edge_query(EDGES[0])), state)  # old value: not in the file
        self.assertNotIn(load.fingerprint(load.edge_query(changed[0])), state)  # new value: never written
        self.assertIn(load.fingerprint(load.edge_query(EDGES[1])), state)  # unchanged: kept
        fake = _fake()
        self.run_load(fake, edges=changed, metrics=False)
        self.assertEqual([b["p_count"] for q, b in fake.calls if q.startswith(load.UPSERT_EDGE)], [10])

    def test_progress_is_saved_every_n_writes(self):
        progress = load.Progress(self.state, {"kept"}, every=2)
        progress.add(load.edge_query(EDGES[0]))
        self.assertFalse(self.state.exists())
        progress.add(load.edge_query(EDGES[1]))
        self.assertEqual(len(load.read_state(self.state)), 3)
        progress.add(load.vertex_query(VERTICES[0]))
        self.assertEqual(len(load.read_state(self.state)), 3)  # not yet saved
        progress.save()
        self.assertEqual(len(load.read_state(self.state)), 4)

    def test_fingerprint_is_stable_and_value_sensitive(self):
        q = load.edge_query(EDGES[0])
        self.assertEqual(load.fingerprint(q), load.fingerprint(load.edge_query(dict(EDGES[0]))))
        self.assertNotEqual(load.fingerprint(q), load.fingerprint(load.edge_query(dict(EDGES[0], lift=1.3))))


if __name__ == "__main__":
    unittest.main()
