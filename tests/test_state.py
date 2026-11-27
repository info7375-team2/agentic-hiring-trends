"""Unit tests for the Blob state sync (etl/state.py) that need no Azure connection."""

import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from etl.common import load_settings
from etl.state import StateSpec, check_file, load_spec, local_state_files

SPEC = StateSpec(("staging.duckdb",), ("load_state", "exchange", "graph_state"), ("exchange/versions/",))


class SpecTest(unittest.TestCase):
    def test_settings(self) -> None:
        spec = load_spec(load_settings())
        self.assertIn("staging.duckdb", spec.files)
        self.assertEqual(set(spec.dirs), {"load_state", "exchange", "graph_state"})

    def test_includes(self) -> None:
        self.assertTrue(SPEC.includes("staging.duckdb"))
        self.assertTrue(SPEC.includes("load_state/jobs.parquet"))
        self.assertTrue(SPEC.includes("graph_state/load_state.parquet"))
        self.assertFalse(SPEC.includes("exchange/versions/x.parquet"))
        self.assertFalse(SPEC.includes("staging_backup.duckdb"))
        self.assertFalse(SPEC.includes("load/full_run.log"))
        self.assertFalse(SPEC.includes("exchange"))


class LocalFilesTest(unittest.TestCase):
    def test_lists_state_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in [
                "staging.duckdb", "staging.duckdb.wal", "other.duckdb", "load_state/jobs.parquet",
                "exchange/embeddings.parquet", "exchange/versions/old.parquet", "exchange/.DS_Store",
                "graph_state/load_state.parquet.part", "extract/extract_stats.csv",
            ]:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"x")
            self.assertEqual(
                local_state_files(root, SPEC),
                ["exchange/embeddings.parquet", "load_state/jobs.parquet", "staging.duckdb"],
            )


class CheckFileTest(unittest.TestCase):
    def test_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.parquet"
            pd.DataFrame({"a": [1, 2]}).to_parquet(good)
            self.assertIsNone(check_file(good))
            cut = Path(tmp) / "cut.parquet"
            cut.write_bytes(good.read_bytes()[:-20])  # a write stopped part-way
            self.assertIsNotNone(check_file(cut))

    def test_duckdb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "s.duckdb"
            con = duckdb.connect(str(good))
            con.execute("CREATE TABLE t AS SELECT 1 AS a")
            con.close()
            self.assertIsNone(check_file(good))
            bad = Path(tmp) / "bad.duckdb"
            bad.write_bytes(b"not a database" * 100)
            self.assertIsNotNone(check_file(bad))

    def test_empty_other_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "x.csv"
            empty.write_bytes(b"")
            self.assertIsNotNone(check_file(empty))


if __name__ == "__main__":
    unittest.main()
