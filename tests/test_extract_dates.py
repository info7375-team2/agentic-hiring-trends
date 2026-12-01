"""Unit tests for the daily-run date selection of S1 (`python -m etl.extract --new`)."""

import os
import tempfile
import unittest
from datetime import date
from unittest import mock

from etl.extract import select_new_dates, write_github_output

FIRST = date(2026, 11, 1)
AVAILABLE = [date(2026, 10, 30), date(2026, 10, 31), date(2026, 11, 1), date(2026, 11, 2), date(2026, 11, 4)]


class SelectNewDatesTest(unittest.TestCase):
    def test_dates_after_the_last_extracted(self) -> None:
        extracted = {date(2026, 10, 30), date(2026, 10, 31)}
        self.assertEqual(
            select_new_dates(AVAILABLE, extracted, FIRST),
            [date(2026, 11, 1), date(2026, 11, 2), date(2026, 11, 4)],
        )

    def test_max_dates_takes_the_earliest(self) -> None:
        extracted = {date(2026, 10, 31)}
        self.assertEqual(select_new_dates(AVAILABLE, extracted, FIRST, 2), [date(2026, 11, 1), date(2026, 11, 2)])

    def test_nothing_new(self) -> None:
        extracted = set(AVAILABLE)
        self.assertEqual(select_new_dates(AVAILABLE, extracted, FIRST), [])

    def test_gaps_before_the_last_date_are_not_filled(self) -> None:
        extracted = {date(2026, 10, 30), date(2026, 11, 2)}
        self.assertEqual(select_new_dates(AVAILABLE, extracted, FIRST), [date(2026, 11, 4)])

    def test_empty_staging_starts_at_first_date(self) -> None:
        self.assertEqual(
            select_new_dates(AVAILABLE, set(), FIRST), [date(2026, 11, 1), date(2026, 11, 2), date(2026, 11, 4)]
        )


class GithubOutputTest(unittest.TestCase):
    def read_output(self, snapshots: list[date]) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out")
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": path}):
                write_github_output(snapshots)
            with open(path, encoding="utf-8") as f:
                return f.read()

    def test_range(self) -> None:
        self.assertEqual(
            self.read_output([date(2026, 11, 1), date(2026, 11, 2)]),
            "dates=2\nstart=2026-11-01\nend=2026-11-02\n",
        )

    def test_no_dates(self) -> None:
        self.assertEqual(self.read_output([]), "dates=0\nstart=\nend=\n")

    def test_no_op_outside_actions(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            write_github_output([date(2026, 11, 1)])  # must not raise


if __name__ == "__main__":
    unittest.main()
