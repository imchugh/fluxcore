"""Tests for domain/flags.py: the one flag-code table."""

import unittest

from fluxcore.domain.flags import FLAG_CODES, GOOD_CODES, L2_FLAGS, L3_FLAGS, flag_attrs


class FlagsTestCase(unittest.TestCase):
    def test_codes_and_names_unique(self):
        self.assertEqual(len(set(FLAG_CODES.values())), len(FLAG_CODES))
        self.assertNotIn(0, FLAG_CODES.values())  # 0 is good, never a cause

    def test_levels_use_known_codes(self):
        for names in (L2_FLAGS, L3_FLAGS):
            self.assertTrue(set(names) <= set(FLAG_CODES))

    def test_flag_attrs_pair_up(self):
        # L3's attrs once listed code 2 with no meaning, because L2 and L3 both
        # named a code "range_check".
        for names in (L2_FLAGS, L3_FLAGS):
            attrs = flag_attrs(names)
            meanings = attrs["flag_meanings"].split()
            self.assertEqual(len(attrs["flag_values"]), len(meanings))
            self.assertEqual(meanings[0], "good")
        self.assertEqual(
            flag_attrs(L3_FLAGS),
            {
                "flag_values": [0, 1, 16, 25, 26],
                "flag_meanings": "good missing L3_range_check fallback "
                "soil_array_dropped",
            },
        )

    def test_kept_codes(self):
        self.assertIn(FLAG_CODES["corrected"], GOOD_CODES)
        self.assertNotIn(FLAG_CODES["range_check"], GOOD_CODES)


if __name__ == "__main__":
    unittest.main()
