"""Unit tests for S3 company display names (etl.clean.readable_company)."""

import unittest

from etl.clean import readable_company


class ReadableCompanyTest(unittest.TestCase):
    def test_names(self) -> None:
        cases = {
            ("greenhouse", "praia-health"): "Praia Health",
            ("smartrecruiters", "collabera2"): "Collabera",
            ("gem", "callibrity-solutions-1"): "Callibrity Solutions",
            ("gem", "civrobotics-com"): "Civrobotics",
            ("ashby", "happyrobot.ai"): "Happyrobot",
            ("ashby", "voltai.careers"): "Voltai",
            ("ashby", "s2"): "S2",
            ("greenhouse", "x9"): "X9",
            ("workday", "pnc/wd5/external"): "PNC",
            ("ashby", "1x"): "1X",
            ("smartrecruiters", "usm2"): "USM",
            ("ashby", "Applied Compute"): "Applied Compute",
        }
        for (source, slug), expected in cases.items():
            self.assertEqual(readable_company(source, slug, {}), expected, slug)

    def test_override_wins(self) -> None:
        overrides = {"workday:ghr": "Bank of America"}
        self.assertEqual(readable_company("workday", "ghr/wd1/us-emplsv", overrides), "Bank of America")


if __name__ == "__main__":
    unittest.main()
