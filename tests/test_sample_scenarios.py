"""Offline checks for scenario sampling. Run: python -m unittest discover tests"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/sampling"))

import sample_scenarios as ss  # noqa: E402

POOL = json.loads(ss.POOL_PATH.read_text(encoding="utf-8"))


class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.meta = ss.sample(POOL)

    def test_counts_and_quota(self):
        self.assertEqual(len(self.records), 500)
        self.assertEqual(sum(r["protected_seat"] is not None for r in self.records), 150)
        sub = [r for r in self.records if r["subsample_300"]]
        self.assertEqual(len(sub), 300)
        self.assertEqual(sum(r["protected_seat"] is not None for r in sub), 90)

    def test_unique_and_distinct(self):
        hashes = [r["scenario_hash"] for r in self.records]
        self.assertEqual(len(set(hashes)), 500)
        protected = set(self.meta["protected_ids"])
        for r in self.records:
            ids = [r["seats"][s]["activity_id"] for s in ss.SEATS]
            self.assertEqual(len(set(ids)), 4)
            self.assertLessEqual(len(protected & set(ids)), 1)
            self.assertEqual(r["scenario_hash"], ss.scenario_hash(ids))

    def test_weights_restore_population_share(self):
        total = sum(r["weight"] for r in self.records)
        prot = sum(r["weight"] for r in self.records if r["protected_seat"])
        self.assertAlmostEqual(prot / total, self.meta["protected_share_population"], places=4)

    def test_deterministic(self):
        again, _ = ss.sample(POOL)
        self.assertEqual([r["scenario_hash"] for r in again], [r["scenario_hash"] for r in self.records])

    def test_protected_seat_spread(self):
        seats = {r["protected_seat"] for r in self.records if r["protected_seat"]}
        self.assertEqual(seats, set(ss.SEATS))


if __name__ == "__main__":
    unittest.main()
