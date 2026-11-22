"""Unit tests for S4 role family and title seniority rules (classify in config/settings.yaml)."""

import unittest

import pandas as pd

from etl.classify import TitleRules, classify_titles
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

    def test_model_building_titles_are_ml(self) -> None:
        self.check({
            "Member of Technical Staff, Frontier Model Development": "ML/AI",
            "Member of Technical Staff - Post-Training": "ML/AI",
            "Research Engineer - Evals": "ML/AI",
            "Member of Technical Staff, Foundation Models": "ML/AI",
            "Software Engineer, Pretraining Data": "ML/AI",
            "Embedded Test and Evaluation Engineer": "General SWE",
        })

    def test_backend_platform_and_graphql(self) -> None:
        self.check({
            "Senior Backend Engineer - Backend Platform": "Backend",
            "Backend Infrastructure Engineer": "Backend",
            "Backend Platform Engineer - AI Operations Platform": "ML/AI",
            "Senior Backend Engineer, Platform": "Backend",
            "Senior Backend / Infrastructure Engineer": "Backend",
            "Senior Cloud/Backend Engineer": "Backend",
            "Staff Software Engineer, Backend (Communications Platform)": "Backend",
            "Platform Backend Engineer": "Backend",
            # An operations word keeps the title in DevOps/SRE/Platform.
            "DevOps Engineer Backend": "DevOps/SRE/Platform",
            "Staff Backend Engineer, Reliability": "DevOps/SRE/Platform",
            "Software Engineer, Backend (Release Engineering)": "DevOps/SRE/Platform",
            "Backend SRE, Cloud Platform": "DevOps/SRE/Platform",
            # Without Backend nothing changes.
            "Senior Software Engineer, Platform": "DevOps/SRE/Platform",
            "Staff Software Engineer, GraphQL": "Backend",
            "Senior Software Engineer, Data Platform": "Data",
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
            "Junior Frontend Engineer": "Entry",
            "Mid-Level AI Engineer": "Mid",
            "Data Engineer, Mid": "Mid",
            "Mid Software Engineer": "Mid",
            "Software Engineer - MID": "Mid",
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

    def test_no_level_words(self) -> None:
        # Left to the LLM (S4 review, 2026-11-20)
        self.check({
            "Associate Software Engineer": None,
            "Associate Member of Technical Staff": None,
            "Full Stack Engineer - Associate": None,
            "Data Analytics Developer, AVP - Credit and Insurance": None,
            "Research Engineer, Mid-Training": None,
            "DevOps Engineer (Mid-Tier)": None,
            "Cloud Security Engineer - Mid-Atlantic region": None,
        })

    def test_stripped_phrases(self) -> None:
        self.check({
            "Member of Technical Staff": None,
            "Senior Member of Technical Staff": "Senior",
            "Principal Member of Technical Staff": "Staff+",
            "Java Developer (Staff Augmentation)": None,
            "Internal Tools Engineer": None,
        })


class CompanyLadderTest(unittest.TestCase):
    NETFLIX = "workday:netflix/wd108/netflix"

    def test_netflix_numbers(self) -> None:
        cases = {
            "Software Engineer 4- Ink": "Mid",
            "Machine Learning Engineer 5 - Ads Measurement": "Senior",
            "Analytics Engineer 5 - Promotional Media": "Senior",
            "Software Engineer 6 - Ads Identity & Privacy": "Staff+",
            "Software Engineer 3- Ink": None,
            "Senior Software Engineer": "Senior",
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(RULES.seniority(title, self.NETFLIX), expected)

    def test_netflix_level_codes(self) -> None:
        cases = {
            "Software Engineer (L4) - CKG": "Mid",
            "Data Engineer (L5)": "Senior",
            "Software Engineer L5, LLM Compute & Serving Systems": "Senior",
            "Software Engineer (L6), Platform Security": "Staff+",
            "Software Engineer L7, Growth Engineering": "Staff+",
            # A range takes its higher level.
            "Machine Learning Engineer (L4/L5) - Studio Media Algorithms": "Senior",
            "Site Reliability Engineer L4/L5 - Live Cloud Platform SRE": "Senior",
            "Software Engineer (L5+L6) - Cloud Application Platform": "Staff+",
            "Staff/ Principal Software Engineer (L6/L7): AI Platform Model Serving": "Staff+",
            "Software Engineer (L3)": None,
            # Not a level code.
            "Software Engineer, L2 Networking": None,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(RULES.seniority(title, self.NETFLIX), expected)

    def test_level_codes_only_for_netflix(self) -> None:
        self.assertIsNone(RULES.seniority("Software Engineer (L5)", "greenhouse:x"))

    def test_other_companies_use_the_general_rules(self) -> None:
        self.assertEqual(RULES.seniority("Machine Learning Engineer 5 - Ads Measurement", "greenhouse:x"), "Staff+")

    def test_classify_titles_uses_company_id(self) -> None:
        titles = pd.DataFrame({
            "job_id": ["a", "b"],
            "title": ["Software Engineer 5", "Software Engineer 5"],
            "company_id": [self.NETFLIX, "greenhouse:x"],
        })
        self.assertEqual(classify_titles(titles, RULES)["title_seniority"].tolist(), ["Senior", "Staff+"])


if __name__ == "__main__":
    unittest.main()
