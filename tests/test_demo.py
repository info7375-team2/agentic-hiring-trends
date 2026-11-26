"""Tests for app.demo: question set, markdown generation, kept findings (no network).

Run: python -m unittest discover tests
"""

import datetime as dt
import unittest

from ai_services.tool_result import ToolResult
from app.agent import AgentAnswer, build_tools
from app.demo import (FINDINGS_END, FINDINGS_PLACEHOLDER, FINDINGS_START, QUESTIONS, extract_findings, render,
                      run_questions, select, tool_match)
from etl.common import load_settings

KEYS = {"id", "category", "question", "shows", "expected", "tools"}


def answer(*tools, text="Sample answer.\n\nSecond line."):
    evidence = [ToolResult(tool=t, rows=[{"a": 1}, {"a": 2}], query="SELECT 1", ru=1.5, note="a note",
                           params={"@v": "<1536-d vector>", "@k": 5, "@raw": [0.1] * 20})
                for t in tools]
    return AgentAnswer(text, evidence, steps=2, usage={"total_tokens": 1234})


def render_one(q, a, existing=None):
    return render([(q, a)], run_date=dt.date(2026, 11, 21), nosql_database="pilot", fixture_trends=True,
                  existing=existing)


class QuestionSetTest(unittest.TestCase):
    def test_well_formed(self):
        ids = [q["id"] for q in QUESTIONS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(QUESTIONS), 14)
        for q in QUESTIONS:
            self.assertEqual(set(q) - {"optional_tools"}, KEYS, q["id"])
            self.assertTrue(all(str(q[k]).strip() for k in KEYS - {"tools"}), q["id"])

    def test_optional_tools_are_real_and_not_expected(self):
        tools = {t["function"]["name"] for t in build_tools(load_settings())}
        for q in QUESTIONS:
            optional = set(q.get("optional_tools", []))
            self.assertLessEqual(optional, tools, q["id"])
            self.assertFalse(optional & set(q["tools"]), q["id"])

    def test_expected_tools_are_real(self):
        names = {t["function"]["name"] for t in build_tools(load_settings())}
        for q in QUESTIONS:
            self.assertLessEqual(set(q["tools"]), names, q["id"])
        self.assertEqual(names, {t for q in QUESTIONS for t in q["tools"]})  # every tool is covered

    def test_select(self):
        self.assertEqual([q["id"] for q in select(["q5", "Q1"])], ["Q1", "Q5"])
        self.assertEqual(len(select(None)), len(QUESTIONS))
        with self.assertRaises(SystemExit):
            select(["Q99"])


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.q = {"id": "Q9", "category": "Multi-tool", "question": "A | B?", "shows": "Shows.",
                  "expected": "Both tools.", "tools": ["skill_trend", "co_occurring_skills"]}

    def test_tool_match(self):
        self.assertTrue(tool_match(self.q, answer("co_occurring_skills", "skill_trend", "skill_trend")))
        self.assertFalse(tool_match(self.q, answer("skill_trend")))
        self.assertTrue(tool_match({**self.q, "tools": []}, answer()))

    def test_optional_tools(self):
        q = {**self.q, "tools": ["skill_trend"], "optional_tools": ["hybrid_search"]}
        self.assertTrue(tool_match(q, answer("skill_trend")))
        self.assertTrue(tool_match(q, answer("skill_trend", "hybrid_search")))
        self.assertFalse(tool_match(q, answer("hybrid_search")))  # the expected tool is still required
        self.assertFalse(tool_match(q, answer("skill_trend", "bridge_skills")))

    def test_markdown(self):
        md = render_one(self.q, answer("skill_trend", "co_occurring_skills"))
        self.assertIn("2026-11-21", md)
        self.assertIn("not real", md)  # fixture trends
        live = render([(self.q, answer("skill_trend"))], run_date=dt.date(2026, 11, 25), nosql_database="jobmarket",
                      fixture_trends=False)
        self.assertNotIn("not real", live)
        self.assertIn("--live-trends", live)
        self.assertIn("| Q9 | Multi-tool | A \\| B? | `skill_trend`, `co_occurring_skills` | "
                      "`skill_trend`, `co_occurring_skills` | ✓ | 4 | 3.0 | 1234 |", md)
        self.assertIn('- `skill_trend` {"@k": 5}: 2 rows, 1.5 RU. Note: a note', md)
        self.assertNotIn("vector", md)
        self.assertIn("> Sample answer.\n>\n> Second line.", md)
        self.assertIn(f"{FINDINGS_START}\n{FINDINGS_PLACEHOLDER}\n{FINDINGS_END}", md)

    def test_no_tool_calls(self):
        md = render_one({**self.q, "tools": []}, answer())
        self.assertIn("| none | none | ✓ | 0 | 0.0 |", md)
        self.assertIn("- No tool calls.", md)

    def test_findings_kept_on_regenerate(self):
        first = render_one(self.q, answer("skill_trend"))
        edited = first.replace(FINDINGS_PLACEHOLDER, "- Q9 misses the graph call.\n\nMore text.")
        second = render_one(self.q, answer("skill_trend", "co_occurring_skills", text="New answer."), edited)
        self.assertIn(f"{FINDINGS_START}\n- Q9 misses the graph call.\n\nMore text.\n{FINDINGS_END}", second)
        self.assertIn("> New answer.", second)
        self.assertEqual(second.count(FINDINGS_START), 1)

    def test_extract_findings_without_markers(self):
        self.assertEqual(extract_findings(None), FINDINGS_PLACEHOLDER)
        self.assertEqual(extract_findings("# old file\n## Findings so far\n- x"), FINDINGS_PLACEHOLDER)

    def test_run_questions(self):
        class FakeAgent:
            def __init__(self):
                self.asked = []

            def ask(self, question):
                self.asked.append(question)
                return answer("hybrid_search")

        agent = FakeAgent()
        results = run_questions(agent, select(["Q1", "Q2"]))
        self.assertEqual(agent.asked, [QUESTIONS[0]["question"], QUESTIONS[1]["question"]])
        self.assertEqual([q["id"] for q, _ in results], ["Q1", "Q2"])


if __name__ == "__main__":
    unittest.main()
