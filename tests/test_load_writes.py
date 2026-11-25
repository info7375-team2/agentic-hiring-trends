"""Tests for the S7 writes in etl.load: state file, changed-only writes, deletes, resume, retries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from azure.cosmos import exceptions

from etl.load import Writer, document_hash, load_container, read_state

RETRY = {"attempts": 3, "wait_seconds": 0}


class FakeContainer:
    """Stores documents by id; `fail_ids` raise a non-retryable error, `throttle` 429s come first."""

    def __init__(self, fail_ids: set[str] | None = None, throttle: int = 0) -> None:
        self.docs: dict[str, dict] = {}
        self.upserts: list[str] = []
        self.deletes: list[str] = []
        self.fail_ids = fail_ids or set()
        self.throttle = throttle

    def _maybe_throttle(self) -> None:
        if self.throttle:
            self.throttle -= 1
            raise exceptions.CosmosHttpResponseError(status_code=429, message="Request rate is large")

    def upsert_item(self, doc: dict, response_hook=None) -> dict:
        self._maybe_throttle()
        if doc["id"] in self.fail_ids:
            raise exceptions.CosmosHttpResponseError(status_code=401, message="Unauthorized")
        self.docs[doc["id"]] = doc
        self.upserts.append(doc["id"])
        response_hook({"x-ms-request-charge": "10"}, doc)
        return doc

    def execute_item_batch(self, operations, partition_key, response_hook=None) -> list[dict]:
        self._maybe_throttle()
        (op, (doc_id,), _), = operations
        assert op == "delete"
        status = 204 if self.docs.pop(doc_id, None) is not None else 404
        self.deletes.append(doc_id)
        response_hook({"x-ms-request-charge": "5"}, [])
        return [{"statusCode": status}]


def docs(n: int, **changes) -> list[dict]:
    out = [{"id": f"j{i}", "company_id": f"c{i % 2}", "title": "Engineer", "last_seen_date": "2026-10-31"}
           for i in range(n)]
    for doc in out:
        doc.update(changes.get(doc["id"], {}))
    return out


class LoadContainerTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name) / "jobs.parquet"

    def run_load(self, container: FakeContainer | None, documents: list[dict], **kwargs):
        writer = Writer(container, RETRY, sleep=lambda _: None) if container is not None else None
        options = {"partition_key": "/company_id", "hash_exclude": ["last_seen_date"], "workers": 2,
                   "save_every": 2}
        options.update(kwargs)
        return load_container("jobs", [documents[i:i + 3] for i in range(0, len(documents), 3)], writer,
                              self.state, **options)

    def test_first_run_writes_everything_and_saves_state(self) -> None:
        c = FakeContainer()
        progress = self.run_load(c, docs(5))
        self.assertEqual(sorted(c.upserts), ["j0", "j1", "j2", "j3", "j4"])
        self.assertEqual((progress.written, progress.ru), (5, 50.0))
        state = read_state(self.state)
        self.assertEqual(state["j1"], ("c1", document_hash(docs(5)[1], ["last_seen_date"])))

    def test_unchanged_and_last_seen_only_are_skipped(self) -> None:
        c = FakeContainer()
        self.run_load(c, docs(4))
        c.upserts.clear()
        self.run_load(c, docs(4, j1={"last_seen_date": "2026-11-24"}, j2={"title": "Senior Engineer"}))
        self.assertEqual(c.upserts, ["j2"])

    def test_full_rewrites_everything(self) -> None:
        c = FakeContainer()
        self.run_load(c, docs(3))
        c.upserts.clear()
        self.run_load(c, docs(3), full=True)
        self.assertEqual(sorted(c.upserts), ["j0", "j1", "j2"])

    def test_documents_no_longer_built_are_deleted(self) -> None:
        c = FakeContainer()
        self.run_load(c, docs(4))
        progress = self.run_load(c, docs(2))
        self.assertEqual(sorted(c.deletes), ["j2", "j3"])
        self.assertEqual(progress.deleted, 2)
        self.assertEqual(sorted(read_state(self.state)), ["j0", "j1"])
        self.assertEqual(sorted(c.docs), ["j0", "j1"])

    def test_sample_run_deletes_nothing(self) -> None:
        c = FakeContainer()
        self.run_load(c, docs(4))
        self.run_load(c, docs(2), complete=False)
        self.assertEqual(c.deletes, [])
        self.assertEqual(len(read_state(self.state)), 4)

    def test_failure_stops_and_resume_writes_only_the_rest(self) -> None:
        c = FakeContainer(fail_ids={"j4"})
        with self.assertRaises(exceptions.CosmosHttpResponseError):
            self.run_load(c, docs(7), workers=1)
        state = read_state(self.state)
        self.assertNotIn("j4", state)                     # the failed write is not in the state
        self.assertTrue(set(state) <= set(c.docs))        # the state never claims an unwritten document
        written_before = set(c.upserts)
        c.fail_ids.clear()
        c.upserts.clear()
        self.run_load(c, docs(7), workers=1)
        self.assertEqual(set(c.upserts), {f"j{i}" for i in range(7)} - written_before)
        self.assertEqual(len(read_state(self.state)), 7)

    def test_throttled_requests_are_retried(self) -> None:
        c = FakeContainer(throttle=2)
        with self.assertLogs("etl.load", level="WARNING"):
            self.run_load(c, docs(2), workers=1)
        self.assertEqual(sorted(c.upserts), ["j0", "j1"])

    def test_throttling_beyond_the_attempts_fails(self) -> None:
        c = FakeContainer(throttle=10)
        with self.assertRaises(exceptions.CosmosHttpResponseError), self.assertLogs("etl.load", level="WARNING"):
            Writer(c, RETRY, sleep=lambda _: None).upsert(docs(1)[0])

    def test_dry_run_sends_nothing_and_keeps_no_state(self) -> None:
        progress = self.run_load(None, docs(3))
        self.assertEqual(progress.written, 3)
        self.assertFalse(self.state.exists())

    def test_delete_of_missing_document_is_fine(self) -> None:
        c = FakeContainer()
        self.assertEqual(Writer(c, RETRY).delete("gone", "c0"), 5.0)

    def test_hash_ignores_integral_float_form(self) -> None:
        self.assertEqual(document_hash({"a": 3.0, "e": [0.0, 0.5]}), document_hash({"a": 3, "e": [0, 0.5]}))
        self.assertNotEqual(document_hash({"a": 1}), document_hash({"a": 2}))


if __name__ == "__main__":
    unittest.main()
