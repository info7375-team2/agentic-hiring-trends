"""Tests for ai_services.trends (skill_trend tool and its fixture). Run: python -m unittest discover tests"""

import json
import unittest

from ai_services.tool_result import ToolResult
from ai_services.trends import (FIXTURE_PATH, FixtureContainer, build_query, segment_values, skill_trend,
                                wilson_interval, z_for_level)
from etl.common import load_settings

SETTINGS = {"thresholds": {"min_prevalence_denominator": 30,
                           "confidence_interval": {"method": "wilson", "level": 0.95}},
            "classify": load_settings()["classify"]}


class FakeContainer:
    """Records the query and returns canned items."""

    def __init__(self, items=None):
        self.items = items or []
        self.calls = []
        self.scopes = []

    def query_items(self, query, parameters=None, enable_cross_partition_query=None, partition_key=None,
                    response_hook=None):
        self.calls.append((query, parameters))
        self.scopes.append({"partition_key": partition_key, "cross": enable_cross_partition_query})
        return list(self.items)


def item(period, job_count, total_jobs):
    return {"period": period, "job_count": job_count, "total_jobs": total_jobs,
            "prevalence_pct": round(100 * job_count / total_jobs, 2)}


class WilsonTest(unittest.TestCase):
    def test_z_for_95_percent(self):
        self.assertAlmostEqual(z_for_level(0.95), 1.959964, places=5)

    def test_known_value_10_of_100(self):
        low, high = wilson_interval(10, 100, z_for_level(0.95))
        self.assertAlmostEqual(low, 0.0552, places=4)
        self.assertAlmostEqual(high, 0.1744, places=4)

    def test_zero_successes_starts_at_zero(self):
        low, high = wilson_interval(0, 50)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0714, places=3)

    def test_all_successes_ends_at_one(self):
        low, high = wilson_interval(50, 50)
        self.assertAlmostEqual(low, 0.9286, places=3)
        self.assertEqual(high, 1.0)

    def test_invalid_counts(self):
        for successes, n in [(1, 0), (-1, 10), (11, 10)]:
            with self.subTest(successes=successes, n=n), self.assertRaises(ValueError):
                wilson_interval(successes, n)


class SkillTrendTest(unittest.TestCase):
    def test_skill_prefix_uses_skill_container_and_partition_field(self):
        skills, cats = FakeContainer([item("2026-04", 10, 100)]), FakeContainer()
        result = skill_trend(skills, cats, SETTINGS, "skill:mcp", since="2026-04")
        self.assertEqual(len(skills.calls), 1)
        self.assertEqual(cats.calls, [])
        sql, params = skills.calls[0]
        self.assertIn("c.skill_id = @subject_id", sql)
        self.assertTrue(sql.endswith("ORDER BY c.period"))
        self.assertEqual({p["name"]: p["value"] for p in params},
                         {"@subject_id": "skill:mcp", "@period_type": "month", "@segment_type": "all",
                          "@segment_value": "all", "@since": "2026-04"})
        self.assertEqual(result.query, sql)
        self.assertEqual(skills.scopes, [{"partition_key": "skill:mcp", "cross": None}])

    def test_category_prefix_uses_category_container(self):
        skills, cats = FakeContainer(), FakeContainer([item("2026", 20, 200)])
        skill_trend(skills, cats, SETTINGS, "cat:agentic_ai", period_type="year")
        self.assertEqual(skills.calls, [])
        self.assertIn("c.category_id = @subject_id", cats.calls[0][0])
        self.assertEqual(cats.scopes[0]["partition_key"], "cat:agentic_ai")

    def test_segment_values_from_vocab(self):
        values = segment_values(SETTINGS)
        self.assertEqual(values["all"], ["all"])
        self.assertIn("General SWE", values["role_family"])
        self.assertEqual(values["seniority"][-1], "Unknown")
        skill_trend(FakeContainer(), FakeContainer(), SETTINGS, "skill:java", segment_type="role_family",
                    segment_value="General SWE")

    def test_no_value_is_inlined_in_sql(self):
        sql, _ = build_query("skill_id", "skill:mcp", "month", "2026-04", "2026-10", "role_family", "Backend")
        for literal in ["skill:mcp", "2026-04", "2026-10", "Backend", "'"]:
            self.assertNotIn(literal, sql)
        self.assertIn("c.period <= @until", sql)

    def test_rows_and_tool_result_fields(self):
        result = skill_trend(FakeContainer([item("2026-04", 10, 100)]), FakeContainer(), SETTINGS, "skill:mcp")
        self.assertIsInstance(result, ToolResult)
        self.assertEqual(result.tool, "skill_trend")
        self.assertEqual(result.ru, 0.0)
        self.assertEqual(result.rows, [{"period": "2026-04", "job_count": 10, "total_jobs": 100,
                                        "prevalence_pct": 10.0, "ci_low_pct": 5.5, "ci_high_pct": 17.4}])
        self.assertEqual(result.params["@subject_id"], "skill:mcp")
        self.assertIn("Wilson 95%", result.note)
        json.loads(result.to_model())

    def test_small_periods_are_left_out_and_noted(self):
        items = [item("2023", 1, 26), item("2024", 5, 30), item("2025", 9, 300)]
        result = skill_trend(FakeContainer(items), FakeContainer(), SETTINGS, "skill:java", period_type="year")
        self.assertEqual([r["period"] for r in result.rows], ["2024", "2025"])
        self.assertIn("1 period(s) left out with fewer than 30 postings: 2023", result.note)

    def test_requested_years_without_documents_are_noted(self):
        """S6 does not write cells under the threshold, so 2023-2024 Entry have no document at all."""
        items = [item("2025", 39, 196), item("2026", 388, 1914)]
        result = skill_trend(FakeContainer(), FakeContainer(items), SETTINGS, "cat:agentic_ai", period_type="year",
                             since="2023", until="2026", segment_type="seniority", segment_value="Entry")
        self.assertIn("No data for 2023, 2024: fewer than 30 postings", result.note)
        self.assertIn("(not zero)", result.note)
        no_since = skill_trend(FakeContainer(), FakeContainer(items), {**SETTINGS, "agent": {"FIRST_YEAR": 2023}},
                               "cat:agentic_ai", period_type="year",
                               segment_type="seniority", segment_value="Entry")
        self.assertIn("No data for 2023, 2024", no_since.note)  # from agent.FIRST_YEAR

    def test_missing_periods(self):
        from ai_services.trends import missing_periods
        self.assertEqual(missing_periods(["2025", "2026"], "year", "2023"), ["2023", "2024"])
        self.assertEqual(missing_periods(["2025", "2026"], "year", None), [])
        self.assertEqual(missing_periods(["2025", "2026"], "year", None, first_year="2023"), ["2023", "2024"])
        self.assertEqual(missing_periods(["2024", "2026"], "year", None), ["2025"])
        # months: only gaps inside the series, not before its start or after the latest month
        self.assertEqual(missing_periods(["2026-01", "2026-03"], "month", "2025-06"), ["2026-02"])
        self.assertEqual(missing_periods(["2025-11", "2026-02"], "month", None), ["2025-12", "2026-01"])
        self.assertEqual(missing_periods([], "year", "2023"), [])

    def test_all_periods_too_small(self):
        result = skill_trend(FakeContainer([item("2023", 1, 10)]), FakeContainer(), SETTINGS, "skill:java",
                             period_type="year")
        self.assertEqual(result.rows, [])
        self.assertIn("No period has enough postings", result.note)

    def test_no_documents(self):
        result = skill_trend(FakeContainer(), FakeContainer(), SETTINGS, "skill:java")
        self.assertEqual(result.rows, [])
        self.assertIn("No trend documents", result.note)

    def test_validation_errors(self):
        cases = [
            ("java", {}),
            ("role:Backend", {}),
            ("skill:", {}),
            ("skill:java", {"period_type": "week"}),
            ("skill:java", {"since": "2026"}),
            ("skill:java", {"period_type": "year", "since": "2026-04"}),
            ("skill:java", {"until": "2026-13"}),
            ("skill:java", {"since": "2026-10", "until": "2026-04"}),
            ("skill:java", {"segment_type": "company"}),
            ("skill:java", {"segment_type": "role_family", "segment_value": "backend"}),
            ("skill:java", {"segment_type": "seniority", "segment_value": "all"}),
            ("skill:java", {"segment_type": "all", "segment_value": "Entry"}),
        ]
        for subject_id, kwargs in cases:
            with self.subTest(subject_id=subject_id, **kwargs), self.assertRaises(ValueError):
                skill_trend(FakeContainer(), FakeContainer(), SETTINGS, subject_id, **kwargs)


class FixtureContainerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = FixtureContainer()

    def test_filters_subject_period_type_segment_and_range(self):
        result = skill_trend(self.container, self.container, SETTINGS, "skill:mcp",
                             since="2026-05", until="2026-07")
        self.assertEqual([r["period"] for r in result.rows], ["2026-05", "2026-06", "2026-07"])

    def test_segment_and_threshold_path(self):
        result = skill_trend(self.container, self.container, SETTINGS, "cat:agentic_ai", period_type="year",
                             segment_type="seniority", segment_value="Entry")
        self.assertEqual([r["period"] for r in result.rows], ["2024", "2025", "2026"])
        self.assertIn("2023", result.note)

    def test_rejects_unexpected_query(self):
        params = [{"name": "@subject_id", "value": "skill:mcp"}, {"name": "@period_type", "value": "month"},
                  {"name": "@segment_type", "value": "all"}, {"name": "@segment_value", "value": "all"}]
        with self.assertRaises(ValueError):
            self.container.query_items("SELECT * FROM c", parameters=params)
        with self.assertRaises(ValueError):
            self.container.query_items("SELECT * FROM c", parameters=[{"name": "@x", "value": 1}])

    def test_rejects_wrong_partition_key(self):
        sql, params = build_query("skill_id", "skill:mcp", "month", None, None, "all", "all")
        self.assertTrue(self.container.query_items(sql, parameters=params, partition_key="skill:mcp"))
        with self.assertRaises(ValueError):
            self.container.query_items(sql, parameters=params, partition_key="skill:java")


class FixtureConsistencyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with FIXTURE_PATH.open(encoding="utf-8") as f:
            data = json.load(f)
        cls.note = data["_note"]
        cls.docs = data["documents"]

    def test_marked_as_sample(self):
        self.assertIn("not real", self.note)

    def test_ids_follow_trend_id_rule_and_are_unique(self):
        ids = []
        for d in self.docs:
            subject = d.get("skill_id") or d.get("category_id")
            self.assertTrue(("skill_id" in d) != ("category_id" in d))
            self.assertTrue(subject.startswith("skill:" if "skill_id" in d else "cat:"))
            self.assertEqual(d["id"], f"{subject}|{d['period']}|{d['period_type']}|"
                                      f"{d['segment_type']}={d['segment_value']}")
            ids.append(d["id"])
        self.assertEqual(len(ids), len(set(ids)))

    def test_counts_and_prevalence_consistent(self):
        for d in self.docs:
            with self.subTest(id=d["id"]):
                self.assertLessEqual(0, d["job_count"])
                self.assertLessEqual(d["job_count"], d["total_jobs"])
                self.assertAlmostEqual(d["prevalence_pct"], 100 * d["job_count"] / d["total_jobs"], delta=0.01)

    def test_same_denominator_across_subjects(self):
        totals = {}
        for d in self.docs:
            key = (d["period"], d["period_type"], d["segment_type"], d["segment_value"])
            totals.setdefault(key, set()).add(d["total_jobs"])
        self.assertTrue(all(len(v) == 1 for v in totals.values()))

    def test_covers_required_subjects_and_threshold_case(self):
        subjects = {d.get("skill_id") or d.get("category_id") for d in self.docs}
        self.assertLessEqual({"skill:mcp", "skill:llm", "skill:java", "skill:react", "skill:claude_code",
                              "cat:agentic_ai", "cat:rag_retrieval", "cat:llm_genai", "cat:ai_coding_tools"},
                             subjects)
        self.assertTrue(any(d["total_jobs"] < 30 for d in self.docs))


if __name__ == "__main__":
    unittest.main()
