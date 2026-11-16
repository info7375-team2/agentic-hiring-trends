"""Tests for shared.cosmos_ids. Run: python -m unittest discover tests"""

import unittest

from shared.cosmos_ids import decode_cosmos_id, encode_cosmos_id

FORBIDDEN = "/\\?#"


class CosmosIdTest(unittest.TestCase):
    def test_workday_id_round_trips_without_forbidden_characters(self):
        job_id = "workday:23andme:/job/Palo-Alto-HQ/Sr-Software-Engineer_2026044"
        encoded = encode_cosmos_id(job_id)
        self.assertFalse(any(c in encoded for c in FORBIDDEN))
        self.assertEqual(decode_cosmos_id(encoded), job_id)

    def test_ids_without_special_characters_are_unchanged(self):
        self.assertEqual(encode_cosmos_id("greenhouse:acme:5165949007"), "greenhouse:acme:5165949007")

    def test_percent_is_encoded_first_so_existing_escapes_survive(self):
        for value in ["a%2Fb/c", "%25%2F", "x?y#z\\w%"]:
            with self.subTest(value=value):
                self.assertEqual(decode_cosmos_id(encode_cosmos_id(value)), value)

    def test_distinct_ids_stay_distinct(self):
        self.assertNotEqual(encode_cosmos_id("a/b"), encode_cosmos_id("a%2Fb"))


if __name__ == "__main__":
    unittest.main()
