"""Tests for ai_services.cosmos.run_query (fakes only, no network). Run: python -m unittest discover tests"""

import unittest
from types import SimpleNamespace

from ai_services.cosmos import run_query
from ai_services.tool_result import ToolResult


class HookContainer:
    """Calls response_hook once per simulated response, like azure-cosmos does per page / sub-request."""

    def __init__(self, charges, last_header="99"):
        self.charges = charges
        self.kwargs = None
        self.client_connection = SimpleNamespace(last_response_headers={"x-ms-request-charge": last_header})

    def query_items(self, sql, parameters=None, response_hook=None, **kwargs):
        self.kwargs = kwargs
        for charge in self.charges:
            response_hook({"x-ms-request-charge": charge}, {"Documents": []})
        return iter([{"id": "a"}, {"id": "b"}])


class NoHookContainer:
    """A fake that accepts but never calls the hook."""

    def __init__(self, last_headers=None):
        if last_headers is not None:
            self.client_connection = SimpleNamespace(last_response_headers=last_headers)

    def query_items(self, sql, parameters=None, **kwargs):
        return [{"id": "a"}]


class RunQueryTest(unittest.TestCase):
    def test_sums_charge_over_every_response(self):
        container = HookContainer(["2.5", "10.25", "3"])
        items, ru = run_query(container, "SELECT * FROM c", [])
        self.assertEqual(items, [{"id": "a"}, {"id": "b"}])
        self.assertAlmostEqual(ru, 15.75)

    def test_header_without_charge_counts_zero(self):
        container = HookContainer(["4", None])
        _, ru = run_query(container, "SELECT * FROM c", [])
        self.assertAlmostEqual(ru, 4.0)

    def test_falls_back_to_last_headers_when_hook_never_fires(self):
        _, ru = run_query(NoHookContainer({"x-ms-request-charge": "7.5"}), "SELECT * FROM c", [])
        self.assertEqual(ru, 7.5)

    def test_zero_without_hook_or_headers(self):
        _, ru = run_query(NoHookContainer(), "SELECT * FROM c", [])
        self.assertEqual(ru, 0.0)

    def test_cross_partition_by_default(self):
        container = HookContainer(["1"])
        run_query(container, "SELECT * FROM c", [])
        self.assertEqual(container.kwargs, {"enable_cross_partition_query": True})

    def test_partition_key_replaces_cross_partition(self):
        container = HookContainer(["1"])
        run_query(container, "SELECT * FROM c", [], partition_key="skill:mcp")
        self.assertEqual(container.kwargs, {"partition_key": "skill:mcp"})


class ToModelTest(unittest.TestCase):
    ROWS = [{"i": i} for i in range(30)]

    def test_default_limit_marks_truncation(self):
        import json
        payload = json.loads(ToolResult("t", self.ROWS, "q").to_model())
        self.assertEqual(payload["row_count"], 30)
        self.assertEqual(len(payload["rows"]), 25)
        self.assertIs(payload["truncated"], True)
        self.assertEqual(payload["rows_shown"], 25)

    def test_custom_limit_and_no_flag_when_all_shown(self):
        import json
        self.assertEqual(json.loads(ToolResult("t", self.ROWS, "q").to_model(limit=5))["rows_shown"], 5)
        payload = json.loads(ToolResult("t", self.ROWS[:3], "q", note="n").to_model(limit=5))
        self.assertNotIn("truncated", payload)
        self.assertNotIn("rows_shown", payload)
        self.assertEqual(payload["note"], "n")


if __name__ == "__main__":
    unittest.main()
