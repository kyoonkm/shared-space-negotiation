"""Run: .venv/bin/python -m unittest discover -s analysis/baselines/tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

# group positions in the toy; state 0 = on/open, 1 = off/closed
MUSIC, WINDOWS, VA = 0, 1, 2
SEP = np.zeros(9, bool)
SEP[[5, 6, 7, 8]] = True


def prefs(*rows):
    P = -np.ones((4, 9), dtype=np.int8)
    for s, row in enumerate(rows):
        for g, v in row.items():
            P[s, g] = v
    return P


TOY = prefs({MUSIC: 0, WINDOWS: 0}, {MUSIC: 0, WINDOWS: 0}, {MUSIC: 0, VA: 0}, {MUSIC: 1})


def welfare(S, P):
    _, r, _ = core.rates(S, P)
    return r.mean(1), r.min(1)


class Toy(unittest.TestCase):
    def test_majority(self):
        S = core.b1(TOY)
        self.assertEqual(len(S), 1)
        u, e = welfare(S, TOY)
        self.assertAlmostEqual(e[0], 0.0)
        self.assertAlmostEqual(u[0], 0.75)

    def test_o_egal(self):
        S = core.o_egal(TOY)
        self.assertEqual(len(S), 1)
        self.assertEqual((S[0, 0, MUSIC], S[0, 0, WINDOWS], S[0, 2, VA]), (1, 0, 0))
        u, e = welfare(S, TOY)
        self.assertAlmostEqual(e[0], 0.5)
        self.assertAlmostEqual(u[0], 0.625)

    def test_o_util_is_the_majority_here(self):
        S = core.o_util(TOY)
        self.assertEqual(len(S), 1)
        u, e = welfare(S, TOY)
        self.assertAlmostEqual(u[0], 0.75)
        self.assertAlmostEqual(e[0], 0.0)

    def test_masks(self):
        lone, common, lone_c, lone_u = core.pref_masks(TOY)
        self.assertEqual(lone.sum(), 2)
        self.assertTrue(lone[3, MUSIC] and lone[2, VA])
        self.assertTrue(lone_c[3, MUSIC] and not lone_c[2, VA])
        self.assertTrue(lone_u[2, VA])
        self.assertEqual(common.sum(), 5)


class Ties(unittest.TestCase):
    def test_tie_is_exact_expectation(self):
        P = prefs({MUSIC: 0}, {MUSIC: 0}, {MUSIC: 1}, {MUSIC: 1})
        S = core.b1(P)
        self.assertEqual(len(S), 2)
        m = core.score(S, P)
        self.assertAlmostEqual(m["u"], 0.5)
        self.assertAlmostEqual(m["e"], 0.0)
        self.assertAlmostEqual(m["common_k"], 2.0)

    def test_md_tie_split(self):
        P = prefs({MUSIC: 0}, {MUSIC: 0}, {MUSIC: 0}, {MUSIC: 1})
        m = core.score(core.b1(P), P)
        self.assertAlmostEqual(m["md_lone_k"], 1.0)
        self.assertAlmostEqual(m["md_none_k"], 0.0)
        # everyone reflected: weight split over all four, one of them the holder
        m = core.score(core.cabin(np.array([[0] * 9], dtype=np.int8)), prefs({0: 0}, {0: 0}, {0: 0}, {1: 0}))
        self.assertAlmostEqual(m["md_lone_k"], 0.25)
        self.assertAlmostEqual(m["md_none_k"], 0.75)

    def test_oracle_ties_dedupe_and_average(self):
        # two opposed pairs on two groups: settings that differ on stated groups stay separate
        P = prefs({MUSIC: 0}, {MUSIC: 1}, {WINDOWS: 0}, {WINDOWS: 1})
        S = core.o_util(P)
        self.assertEqual(len(S), 4)  # 2 x 2 stated, all 7 unstated groups collapsed
        m = core.score(S, P)
        self.assertAlmostEqual(m["lone_k"], 2.0)

    def test_uncontested_lone_kept_by_majority(self):
        P = prefs({VA: 0}, {MUSIC: 0}, {MUSIC: 0}, {MUSIC: 0})
        m = core.score(core.b1(P), P)
        self.assertEqual((m["lone_k"], m["lone_n"]), (1.0, 1))


class Zero(unittest.TestCase):
    def test_zero_preference_occupant_excluded(self):
        P = prefs({MUSIC: 0}, {MUSIC: 1}, {MUSIC: 1}, {})
        m = core.score(core.b1(P), P)
        self.assertEqual(m["n_elig"], 3)
        self.assertAlmostEqual(m["e"], 0.0)
        self.assertAlmostEqual(m["u"], 2 / 3)


class Zoned(unittest.TestCase):
    def test_b2_own_state_on_separable(self):
        P = prefs({5: 0, MUSIC: 0}, {5: 1, MUSIC: 0}, {MUSIC: 1}, {})
        S = core.b2(P, SEP)
        self.assertEqual(S[0, 0, 5], 0)
        self.assertEqual(S[0, 1, 5], 1)
        self.assertEqual(S[0, 2, MUSIC], 0)

    def test_zoned_oracle_all_kept_when_only_separable_conflict(self):
        P = prefs({5: 0}, {5: 1}, {6: 0}, {6: 1})
        u, e = welfare(core.o_egal_zoned(P, SEP), P)
        self.assertAlmostEqual(e[0], 1.0)
        self.assertAlmostEqual(u[0], 1.0)


class Properties(unittest.TestCase):
    def test_random_scenarios(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            P = rng.choice([-1, 0, 1], size=(4, 9), p=[0.3, 0.35, 0.35]).astype(np.int8)
            if (P >= 0).sum(1).min() == 0:
                continue
            umax, emax = core.bounds(P)
            ue, ee = welfare(core.o_egal(P), P)
            uu, eu = welfare(core.o_util(P), P)
            ul, el = welfare(core.o_leximin(P), P)
            uz, ez = welfare(core.o_egal_zoned(P, SEP), P)
            ub, eb = welfare(core.b1(P), P)
            self.assertTrue(np.allclose(ee, emax))
            self.assertTrue(np.allclose(uu, umax))
            self.assertTrue(np.allclose(el, emax))
            self.assertTrue(np.allclose(ue, ue[0]))  # ties share both keys
            self.assertTrue(np.allclose(eu, eu[0]))
            self.assertTrue(ee.min() + 1e-9 >= eu.max())
            self.assertTrue(uu.min() + 1e-9 >= ue.max())
            self.assertTrue((ez + 1e-9 >= ee.max()).all())
            self.assertTrue((eb <= emax + 1e-9).all() and (ub <= umax + 1e-9).all())
            # brute force against a direct Python computation
            best = 0.0
            for c in core.combos(9):
                rs = [np.mean(c[P[s] >= 0] == P[s][P[s] >= 0]) for s in range(4)]
                best = max(best, min(rs))
            self.assertAlmostEqual(best, emax)


if __name__ == "__main__":
    unittest.main()
