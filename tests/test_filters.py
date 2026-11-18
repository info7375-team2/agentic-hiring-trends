"""Unit tests for the S1 title and location filters (config/settings.yaml `filters`)."""

import unittest

from etl.common import load_settings
from etl.extract import (
    TITLE_EXCLUDED,
    TITLE_KEPT,
    TITLE_NOT_INCLUDED,
    classify_location,
    classify_title,
    classify_url_location,
    compile_filters,
)

FILTERS = compile_filters(load_settings()["filters"])


class LocationTest(unittest.TestCase):
    def assertLocation(self, location: str, expected: str) -> None:
        self.assertEqual(classify_location(location, FILTERS), expected, location)

    def test_georgia_state_and_country(self) -> None:
        self.assertLocation("Atlanta, Georgia", "us")
        self.assertLocation("Georgia", "us")
        self.assertLocation("Bulgaria, Georgia, Poland, Romania, Uzbekistan", "non_us")
        self.assertLocation("Tbilisi, Georgia", "non_us")
        self.assertLocation("Georgia, United States", "us")

    def test_country_before_state_code_stays_us(self) -> None:
        self.assertLocation("South Jordan, UT", "us_state_code_only")
        self.assertLocation("Panama City, FL", "us_state_code_only")
        self.assertLocation("Lebanon, NH", "us_state_code_only")

    def test_non_us(self) -> None:
        self.assertLocation("Pune, IN", "non_us")
        self.assertLocation("Chennai, TN, India", "non_us")
        self.assertLocation("Lagos, Nigeria", "non_us")
        self.assertLocation("Remote, Canada", "non_us")

    def test_us(self) -> None:
        self.assertLocation("Remote (United States | Canada)", "us")
        self.assertLocation("Albuquerque, New Mexico", "us")
        self.assertLocation("Austin, TX", "us_state_code_only")

    def test_url_location(self) -> None:
        self.assertEqual(classify_url_location("Bogot DC", FILTERS), "non_us")
        self.assertEqual(classify_url_location("Seattle WA USA", FILTERS), "us")
        self.assertEqual(classify_url_location("Washington DC", FILTERS), "us")


class TitleTest(unittest.TestCase):
    def assertTitle(self, title: str, expected: str) -> None:
        self.assertEqual(classify_title(title, FILTERS)[0], expected, title)

    def test_kept(self) -> None:
        for title in [
            "Associate Staff Engineer, Machine Learning",
            "Senior Engineer - Machine Learning - Regulatory",
            "Sr. Engineer, AI Platform",
            "Sr. Staff Engineer (Reliability Engineering)",
            "Forward Deployment Engineer",
            "Senior Systems Reliability Engineer",
            "Founding Engineer",
            "Product Security Engineer",
            "Senior Application Security Engineer",
            "Cloud Security Engineer",
            "AI Security Engineer",
            "DevSecOps Engineer",
            "WebApp Offensive Security Software Engineer",
            "Mobile Engineer, iOS",
            "Mobile Engineer",
            "Java with Micro Services Technology Architect",
            ".Net Architect",
            "Integration Build Engineer",
            "Build & Release Engineer",
            "Senior Build Engineer, CI/CD Efficiency",
            "Principal Engineer, Distributed Systems",
            "Staff Engineer, Compiler",
            "Senior Android Engineer",
            "Software Development Engineer in Test",
        ]:
            self.assertTitle(title, TITLE_KEPT)

    def test_excluded(self) -> None:
        for title in [
            "Mobile Building Engineer",
            "Content Developer I",
            "Founding Engineer, Next-Gen Geothermal",
            "Raw Materials Developer, Accessories",
            "Mobile HVAC Engineer",
            "Design Release Engineer",
            "Design and Release Engineer",
            "Technical Project Developer",
            "Network Security Web Engineer",
            "Corporate Security Web Engineer",
            "Space Systems Reliability Engineer",
        ]:
            self.assertTitle(title, TITLE_EXCLUDED)

    def test_not_included(self) -> None:
        for title in ["Staff Engineer", "Principal Engineer", "Senior Security Engineer II",
                      "Engineer ServiceNow IT Asset Management", "Principal EDA R&D Engineer",
                      "Systems Architect - POSIX", "Spacecraft Build Engineer", "Mechanical Build Engineer"]:
            self.assertTitle(title, TITLE_NOT_INCLUDED)


if __name__ == "__main__":
    unittest.main()
