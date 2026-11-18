"""Unit tests for S3 description checks of ambiguous titles (clean.description_checks)."""

import unittest

import duckdb

from etl.clean import find_by_description
from etl.common import load_settings

CHECKS = load_settings()["clean"]["description_checks"]


class DescriptionCheckTest(unittest.TestCase):
    def test_facilities_mobile_engineer(self) -> None:
        con = duckdb.connect()
        con.execute("CREATE TABLE stg_job (job_id VARCHAR, title VARCHAR)")
        con.execute("CREATE TABLE clean_job_text (job_id VARCHAR, description_text VARCHAR)")
        jobs = [
            ("a", "Mobile Engineer", "Perform HVAC, plumbing and preventive maintenance for tenants."),
            ("b", "Senior Mobile Engineer", "Build our iOS and Android apps with React Native."),
            ("c", "Mobile Engineer", None),
            ("d", "Mobile Engineer, iOS", "Handle work orders."),
        ]
        con.executemany("INSERT INTO stg_job VALUES (?, ?)", [(j, t) for j, t, _ in jobs])
        con.executemany("INSERT INTO clean_job_text VALUES (?, ?)", [(j, d) for j, _, d in jobs])
        self.assertEqual(find_by_description(con, CHECKS)["job_id"].tolist(), ["a"])


if __name__ == "__main__":
    unittest.main()
