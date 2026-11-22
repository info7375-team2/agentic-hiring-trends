"""Tests for ai_services.seniority. Run: python -m unittest discover tests"""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_services.seniority import parse_answer, run, seniority_from
from etl.common import load_settings

THRESHOLDS = {"Mid": 2, "Senior": 5, "Staff+": 8}


class ParseAnswerTest(unittest.TestCase):
    def test_valid_answer(self):
        self.assertEqual(parse_answer('{"min_years_experience": 3, "level": "Senior"}'), (3.0, "Senior"))

    def test_nulls(self):
        self.assertEqual(parse_answer('{"min_years_experience": null, "level": null}'), (None, None))

    def test_number_as_string(self):
        self.assertEqual(parse_answer('{"min_years_experience": "5+", "level": null}'), (5.0, None))

    def test_invalid_values_become_none(self):
        for content in ['{"min_years_experience": -1, "level": "Expert"}',
                        '{"min_years_experience": 60, "level": "senior"}',
                        '{"min_years_experience": true, "level": 3}',
                        '{"min_years_experience": "several", "level": null}']:
            with self.subTest(content=content):
                self.assertEqual(parse_answer(content), (None, None))

    def test_not_json(self):
        for content in [None, "", "Senior", "[3]"]:
            with self.subTest(content=content):
                self.assertEqual(parse_answer(content), (None, None))


class SeniorityFromTest(unittest.TestCase):
    def test_years_boundaries(self):
        cases = [(0, "Entry"), (1.5, "Entry"), (2, "Mid"), (4.5, "Mid"), (5, "Senior"),
                 (7, "Senior"), (8, "Staff+"), (15, "Staff+")]
        for years, expected in cases:
            with self.subTest(years=years):
                self.assertEqual(seniority_from(years, None, THRESHOLDS), expected)

    def test_years_win_over_stated_level(self):
        self.assertEqual(seniority_from(3, "Senior", THRESHOLDS), "Mid")

    def test_stated_level_without_years(self):
        self.assertEqual(seniority_from(None, "Staff+", THRESHOLDS), "Staff+")

    def test_nothing_stated_is_unknown(self):
        self.assertEqual(seniority_from(None, None, THRESHOLDS), "Unknown")


class FakeClient:
    """Answers like the chat API: years from a lookup by title, counting calls."""

    def __init__(self, answers: dict[str, dict]):
        self.answers, self.calls, self._lock = answers, 0, threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, messages, **kwargs):
        with self._lock:
            self.calls += 1
        title = messages[1]["content"].split("\n", 1)[0].removeprefix("Title: ")
        message = SimpleNamespace(content=json.dumps(self.answers[title]))
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings()
        self.settings["ai"]["SENIORITY_PART_SIZE"] = 2
        self.tmp = Path(tempfile.mkdtemp())
        self.input = self.tmp / "needs.parquet"
        self.output = self.tmp / "out.parquet"
        pd.DataFrame({
            "job_id": ["a", "b", "c"],
            "title": ["Engineer A", "Engineer B", "Engineer C"],
            "description_text": ["5+ years", "new grads welcome", "nothing"],
        }).to_parquet(self.input, index=False)
        self.answers = {
            "Engineer A": {"min_years_experience": 5, "level": None},
            "Engineer B": {"min_years_experience": None, "level": "Entry"},
            "Engineer C": {"min_years_experience": None, "level": None},
        }

    def test_writes_contract_columns_and_resumes_without_new_calls(self):
        client = FakeClient(self.answers)
        out = run(self.input, self.output, None, self.settings, client=client)
        self.assertEqual(list(out.columns), ["job_id", "seniority", "min_years_experience"])
        self.assertEqual(pq.read_schema(self.output).field("job_id").type, pa.string())
        self.assertEqual(dict(zip(out.job_id, out.seniority)), {"a": "Senior", "b": "Entry", "c": "Unknown"})
        self.assertEqual(out.min_years_experience.tolist()[0], 5.0)
        self.assertTrue(pd.isna(out.min_years_experience.tolist()[1]))
        self.assertFalse(self.output.with_name(self.output.name + ".parts").exists())

        again = FakeClient(self.answers)
        run(self.input, self.output, None, self.settings, client=again)
        self.assertEqual(again.calls, 0)

    def test_limit_labels_a_sample_and_the_rest_later(self):
        client = FakeClient(self.answers)
        self.assertEqual(len(run(self.input, self.output, 2, self.settings, client=client)), 2)
        rest = FakeClient(self.answers)
        self.assertEqual(len(run(self.input, self.output, None, self.settings, client=rest)), 3)
        self.assertEqual(rest.calls, 1)


if __name__ == "__main__":
    unittest.main()
