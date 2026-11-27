"""Offline checks for merging Drive&Act and Kinetics. Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/data"))

import merge_pool as mp  # noqa: E402


class MergePool(unittest.TestCase):
    def test_driveandact_parse(self):
        items = mp.load_driveandact()
        self.assertEqual(len(items), 13)
        self.assertEqual(items[0], {"id": "eating", "description": "eating a snack or meal"})

    def test_clean_phrase(self):
        for raw, clean in [("crying in seat", "crying"), ("singing in the seat", "singing"),
                           ("doing front raises seated", "doing front raises"),
                           ("taking photos from seat", "taking photos"), ("Knitting while seated", "knitting"),
                           ("sitting still", "sitting still")]:
            self.assertEqual(mp.clean_phrase(raw), clean)

    def test_duplicate_phrase_fails(self):
        da = [{"id": "sleeping_da", "description": "sleeping"}]
        ki = [{"label": "sleeping", "phrase": "sleeping in seat", "protected_state": True}]
        with self.assertRaises(SystemExit):
            mp.merge(da, ki)

    def test_merge_fields(self):
        pool = mp.merge([{"id": "eating", "description": "eating a snack"}],
                        [{"label": "knitting", "phrase": "knitting while seated", "protected_state": False}])
        self.assertEqual(pool[1], {"id": "knitting", "phrase": "knitting", "source": "kinetics700",
                                   "source_label": "knitting", "protected_state": False})


if __name__ == "__main__":
    unittest.main()
