"""Unit tests for S4 role family and title seniority rules (classify in config/settings.yaml)."""

import unittest

from etl.classify import TitleRules
from etl.common import load_settings

RULES = TitleRules.from_settings(load_settings()["classify"])


class RoleFamilyTest(unittest.TestCase):
    def check(self, cases: dict[str, str]) -> None:
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(RULES.role_family(title), expected)

    def test_families(self) -> None:
        self.check({
            "Machine Learning Engineer": "ML/AI",
            "Software Engineer, AI Agents": "ML/AI",
            "Senior Data Engineer": "Data",
            "Analytics Engineer": "Data",
            "Site Reliability Engineer": "DevOps/SRE/Platform",
            "Platform Engineer": "DevOps/SRE/Platform",
            "iOS Engineer": "Mobile",
            "Frontend Engineer": "Frontend",
            "UI Developer": "Frontend",
            "Full Stack Engineer": "Full-stack",
            "Backend Engineer": "Backend",
            "Java Developer": "Backend",
            "Go Engineer": "Backend",
            ".Net Developer with SharePoint experience": "Backend",
            "C# Developer": "Backend",
            "Sr. C# .NET Developer": "Backend",
            "ASP.NET Developer": "Backend",
            "A.I. Engineer": "ML/AI",
            "Software Engineer": "General SWE",
            "Firmware Engineer": "General SWE",
        })

    def test_first_match_wins(self) -> None:
        self.check({
            "ML Data Engineer": "ML/AI",
            "Data Platform Engineer": "Data",
            "Mobile Platform Engineer": "DevOps/SRE/Platform",
            "Full Stack Engineer (React, Node)": "Full-stack",
            "Frontend Engineer (React)": "Frontend",
        })

    def test_go_to_market_is_not_backend(self) -> None:
        self.assertEqual(RULES.role_family("Go-To-Market Software Engineer"), "General SWE")


class SeniorityTest(unittest.TestCase):
    def check(self, cases: dict[str, str | None]) -> None:
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(RULES.seniority(title), expected)

    def test_words(self) -> None:
        self.check({
            "Software Engineer Intern": "Intern",
            "Software Engineer, Co-op": "Intern",
            "Software Engineer - New Grad (2027)": "Entry",
            "Software Engineer - Recent Grad": "Entry",
            "Associate Software Engineer": "Entry",
            "Junior Frontend Engineer": "Entry",
            "Mid-Level AI Engineer": "Mid",
            "Senior Software Engineer": "Senior",
            "Sr. Data Engineer": "Senior",
            "Lead Software Engineer": "Senior",
            "Staff Software Engineer": "Staff+",
            "Principal Engineer, Distributed Systems": "Staff+",
            "Software Engineer": None,
            "Founding Engineer": None,
        })

    def test_levels(self) -> None:
        self.check({
            "Software Engineer I": "Entry",
            "Software Engineer 1": "Entry",
            "Software Engineer II": "Mid",
            "Software Development Engineer in Test II": "Mid",
            "Software Engineer, Mobile (SDE2)": "Mid",
            "Software Engineer III": "Senior",
            "Software Engineer IV": "Staff+",
            "Machine Learning Engineer, Level 5": "Staff+",
        })

    def test_precedence_and_ranges(self) -> None:
        self.check({
            "Senior Staff Software Engineer": "Staff+",
            "Senior Associate - Software Engineer": "Senior",
            "Senior Software Engineer II": "Senior",
            "Software Engineer II/III": "Senior",
            "Software Engineer 2/3": "Senior",
            "Senior / Staff Software Engineer": "Staff+",
        })

    def test_stripped_phrases(self) -> None:
        self.check({
            "Member of Technical Staff": None,
            "Senior Member of Technical Staff": "Senior",
            "Principal Member of Technical Staff": "Staff+",
            "Java Developer (Staff Augmentation)": None,
            "Internal Tools Engineer": None,
        })


if __name__ == "__main__":
    unittest.main()
