"""Dependency-free checks for the offline phonetic fallback units."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sano_g2p import phonetic_units


class PhoneticUnitsTest(unittest.TestCase):
    def test_voice_maps_and_letter_sounds(self):
        for language in ("vi", "id"):
            with self.subTest(language=language):
                config = json.loads((ROOT / "sano-reference" / language /
                                     "piper-phoneme-config.json").read_text())
                ids = {symbol: values[0] for symbol, values in config["phoneme_id_map"].items()}
                units = dict(phonetic_units(language, ids))
                for letter in "abcdefghijklmnopqrstuvwxyz":
                    self.assertTrue(units["@g2p:" + letter])
                self.assertEqual(units["@g2p:p"], bytes([ids["p"]]))
                self.assertEqual(units["@g2p:ng"], bytes([ids["ŋ"]]))
                self.assertEqual(units["@g2p:stress"], bytes([ids["ˈ"]]))
                for tokens in units.values():
                    self.assertFalse(set(tokens) & {0, 1, 2, ids[" "]})
                self.assertNotIn("sano", units)
                self.assertNotIn("piperlite", units)

    def test_unsupported_language_uses_existing_fallback(self):
        self.assertEqual(phonetic_units("en", {}), [])


if __name__ == "__main__":
    unittest.main()
