"""Tests for the S3 duplicate rules in etl.clean: other company_id and location copies."""

from __future__ import annotations

import unittest
from datetime import date

import duckdb
import pandas as pd

from etl.clean import build_clean_job, normalize_inline, title_location_suffix
from etl.common import load_settings

SETTINGS = load_settings()
SETTINGS_CLEAN = SETTINGS["clean"]
STATE_CODES = SETTINGS["filters"]["us_location"]["state_codes"]
CFG = {
    "min_description_chars": 5,
    "location_copies": {**SETTINGS_CLEAN["location_copies"], "window_days": 60},
    "test_posting": {},
    "description_checks": [],
}

D_SPEECH, D_OTHER, D_LP, D_ACME = "Speechify job text", "Another job text", "Launch Potato text", "Acme job text"
D_WAVE, D_X = "Wave job text", "Xco job text"

# job_id, source, slug, title, locations, description, first_seen, is_active
POSTINGS = [
    # One Speechify job in three cities (city in the title): s3 is kept (active, seen first).
    ("s1", "greenhouse", "speechify", "Software Engineer, Platform - Denver, CO, USA", ["Denver, CO"], D_SPEECH, "2026-04-17", False),
    ("s2", "greenhouse", "speechify", "Software Engineer, Platform - Austin, TX, USA", ["Austin, TX"], D_SPEECH, "2026-04-20", True),
    ("s3", "greenhouse", "speechify", "Software Engineer, Platform - Boston, MA, USA", ["Boston, MA"], D_SPEECH, "2026-04-18", True),
    # Same title, another description: another job.
    ("s4", "greenhouse", "speechify", "Software Engineer, Platform - Denver, CO, USA", ["Denver, CO"], D_OTHER, "2026-04-17", True),
    # No description: never a location copy.
    ("s5", "greenhouse", "speechify", "Software Engineer, Platform - Miami, FL, USA", ["Miami, FL"], None, "2026-04-17", True),
    ("s6", "greenhouse", "speechify", "Software Engineer, Platform - Tampa, FL, USA", ["Tampa, FL"], None, "2026-04-17", True),
    # Same title and description in two locations, no city in the title.
    ("lp1", "lever", "launchpotato", "Lead Data Engineer", ["Austin, TX"], D_LP, "2026-05-01", True),
    ("lp2", "lever", "launchpotato", "Lead Data Engineer", ["Denver, CO"], D_LP, "2026-05-01", True),
    # Acme: a1 and a3 are one job on Greenhouse (same key, so both kept by the first rule);
    # a2 repeats it on Ashby. a1 is the first rule's kept posting (seen first), but a3 is kept
    # among the location copies (active), so a2 must end up pointing to a3.
    ("a1", "greenhouse", "acme", "Backend Engineer", ["New York, NY"], D_ACME, "2026-04-17", False),
    ("a2", "ashby", "acme", "Backend Engineer", ["New York, NY"], D_ACME, "2026-04-19", True),
    ("a3", "greenhouse", "acme", "Backend Engineer", ["New York, NY"], D_ACME, "2026-04-18", True),
    # 60-day window by posting date: w1 (May 1) and w2 (Jun 30, 60 days later) are one cluster;
    # w3 (Jul 1, 61 days after w1) starts a new one with w4 (Aug 1). The window counts from the
    # cluster's first posting (w2 → w3 is one day, but w1 → w3 is 61).
    ("w1", "ashby", "wave", "Data Engineer - Austin, TX", ["Austin, TX"], D_WAVE, "2026-05-01", False),
    ("w2", "ashby", "wave", "Data Engineer - Denver, CO", ["Denver, CO"], D_WAVE, "2026-06-30", True),
    ("w3", "ashby", "wave", "Data Engineer - Boston, MA", ["Boston, MA"], D_WAVE, "2026-07-01", False),
    ("w4", "ashby", "wave", "Data Engineer - Miami, FL", ["Miami, FL"], D_WAVE, "2026-08-01", True),
    # Not a US state code: "- Lead, AI" is not a location, so the titles differ and both stay.
    ("x1", "lever", "xco", "Software Engineer - Lead, AI", ["Austin, TX"], D_X, "2026-05-01", True),
    ("x2", "lever", "xco", "Software Engineer - Lead, ML", ["Austin, TX"], D_X, "2026-05-01", True),
]


def build_stg(con: duckdb.DuckDBPyConnection) -> None:
    rows = []
    for job_id, source, slug, title, locations, _, first_seen, active in POSTINGS:
        seen = date.fromisoformat(first_seen)
        rows.append({
            "job_id": job_id, "source": source, "source_slug": slug, "title": title, "department": None,
            "apply_url": f"https://example.com/{job_id}", "employment_type": None, "locations": locations,
            "location_basis": "locations", "url_location": None, "remote": None, "posted_at": None,
            "posted_date": seen, "updated_at": None, "salary_min": None, "salary_max": None,
            "salary_currency": None, "salary_period": None, "first_seen_date": seen, "last_seen_date": seen,
            "n_snapshots": 1, "is_active": active,
        })
    con.register("stg_df", pd.DataFrame(rows))
    con.execute("""CREATE TABLE stg_job AS SELECT * REPLACE (CAST(department AS VARCHAR) AS department,
        CAST(employment_type AS VARCHAR) AS employment_type, CAST(url_location AS VARCHAR) AS url_location,
        CAST(remote AS BOOLEAN) AS remote, CAST(posted_at AS VARCHAR) AS posted_at,
        CAST(updated_at AS VARCHAR) AS updated_at, CAST(salary_min AS DOUBLE) AS salary_min,
        CAST(salary_max AS DOUBLE) AS salary_max, CAST(salary_currency AS VARCHAR) AS salary_currency,
        CAST(salary_period AS VARCHAR) AS salary_period) FROM stg_df""")
    texts = pd.DataFrame([(p[0], p[5]) for p in POSTINGS if p[5]], columns=["job_id", "description_text"])
    con.register("text_df", texts)
    con.execute("CREATE TABLE clean_job_text AS SELECT * FROM text_df")


class DuplicateRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.addCleanup(self.con.close)
        self.con.create_function("clean_inline", normalize_inline, ["VARCHAR"], "VARCHAR", null_handling="special")
        build_stg(self.con)
        build_clean_job(self.con, CFG, STATE_CODES)
        self.rows = {r[0]: r[1:] for r in self.con.execute(
            "SELECT job_id, duplicate_of, duplicate_reason FROM clean_job").fetchall()}

    def test_city_in_title(self) -> None:
        self.assertEqual(self.rows["s3"], (None, None))
        self.assertEqual(self.rows["s1"], ("s3", "location_copy"))
        self.assertEqual(self.rows["s2"], ("s3", "location_copy"))

    def test_other_description_or_none_is_kept(self) -> None:
        for job_id in ("s4", "s5", "s6"):
            with self.subTest(job_id=job_id):
                self.assertEqual(self.rows[job_id], (None, None))

    def test_same_title_other_location(self) -> None:
        self.assertEqual(self.rows["lp1"], (None, None))   # same date and state: smallest id
        self.assertEqual(self.rows["lp2"], ("lp1", "location_copy"))

    def test_other_company_points_to_the_copy_kept(self) -> None:
        self.assertEqual(self.rows["a3"], (None, None))
        self.assertEqual(self.rows["a1"], ("a3", "location_copy"))
        self.assertEqual(self.rows["a2"], ("a3", "other_company"))

    def test_every_duplicate_points_to_a_kept_posting(self) -> None:
        bad = self.con.execute(
            "SELECT count(*) FROM clean_job a JOIN clean_job b ON a.duplicate_of = b.job_id "
            "WHERE b.duplicate_of IS NOT NULL").fetchone()[0]
        self.assertEqual(bad, 0)

    def test_window_by_posting_date(self) -> None:
        self.assertEqual(self.rows["w2"], (None, None))               # active in the first cluster
        self.assertEqual(self.rows["w1"], ("w2", "location_copy"))     # exactly 60 days: same cluster
        self.assertEqual(self.rows["w4"], (None, None))               # active in the second cluster
        self.assertEqual(self.rows["w3"], ("w4", "location_copy"))     # 61 days: new cluster

    def test_not_a_state_code_is_kept(self) -> None:
        self.assertEqual(self.rows["x1"], (None, None))
        self.assertEqual(self.rows["x2"], (None, None))

    def test_title_location_suffix(self) -> None:
        pattern = title_location_suffix(CFG["location_copies"], STATE_CODES)
        cases = {
            "Software Engineer, Data Infrastructure & Acquisition - Knoxville, TN, USA":
                "Software Engineer, Data Infrastructure & Acquisition",
            "Senior Engineer (New York, NY)": "Senior Engineer",
            "Backend Engineer - Washington, DC": "Backend Engineer",
            "Software Engineer - San Juan, PR": "Software Engineer",
            "Backend Engineer": "Backend Engineer",
            "Software Engineer II": "Software Engineer II",
            # Two upper-case letters that are not a US state code stay in the title.
            "Software Engineer - Lead, AI": "Software Engineer - Lead, AI",
            "Platform Engineer - Remote, EU": "Platform Engineer - Remote, EU",
            "Data Engineer (Toronto, ON)": "Data Engineer (Toronto, ON)",
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(self.con.execute("SELECT regexp_replace(?, ?, '')", [title, pattern]).fetchone()[0],
                                 expected)


if __name__ == "__main__":
    unittest.main()
