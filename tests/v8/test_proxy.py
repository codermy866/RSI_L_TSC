import unittest

import numpy as np

from decision_v6.replay import reader, states
from decision_v8.probe import cfg8, cuts, menu, shift, summary


class TestProxy(unittest.TestCase):
    def test_equal_cost(self):
        q = np.full((1, 17), 0.2)
        q[:, 5] = np.nan
        np.testing.assert_allclose(menu(q), [[0.175, 0.175, 0]])

    def test_joint_translation(self):
        x = np.arange(8.0)[:, None, None] + np.array([[[2, 1, 0]]])
        a, b = np.array([0]), np.array([1])
        self.assertTrue((shift(x, a, b, np.ones(1)) == 0).all())
        self.assertGreater(shift(x, a, b, np.ones(1), True)[0, 0], 0)

    def test_stop(self):
        x = np.arange(8.0)[:, None, None] * np.array([[[2, 1, 0]]])
        a, b = np.array([0]), np.array([2])
        np.testing.assert_allclose(
            shift(x, a, b, np.ones(1)), shift(x, a, b, np.ones(1), True)
        )

    def test_deletion(self):
        for seed in cfg8["seeds"]:
            for g in cuts(seed).values():
                self.assertEqual(g.shape, (8, 3))
                self.assertTrue(all(len(set(j)) == 3 for j in g))

    def test_permutation(self):
        z = np.random.default_rng(1).normal(size=(10, 10, 32))
        np.testing.assert_allclose(summary(z), summary(z[:, ::-1]))

    def test_visibility(self):
        e, _ = reader("enshi", 17)
        ii = e.s["verify"][:2]
        t = states(e, ii, "A1")
        e.c.labels[:] = 0
        e.c.evidence[ii, :8] = 333
        e.cache.clear()
        u = states(e, ii, "A1")
        for key in ["x", "f", "p", "m", "L"]:
            np.testing.assert_allclose(getattr(t, key), getattr(u, key))
        # Perturb every other OCT, compare only the state querying the first point.
        e.c.evidence[ii, 9:] = 222
        e.cache.clear()
        s = states(e, ii, "A1")
        for key in ["x", "f", "p"]:
            np.testing.assert_allclose(getattr(t, key)[::12], getattr(s, key)[::12])


class TestDecision(unittest.TestCase):
    def test_gate(self):
        import pandas as pd

        from decision_v8.stats import classify

        rows = pd.DataFrame(
            {
                "reference": ["base", "base", "independent", "random"],
                "gain": [0.005, 0.001, 0.001, 0.001],
                "minimum": [0.0025, 0.000025, 0.0025, 0.0025],
                "upper": [0.01, 0.002, 0.002, 0.002],
                "holm": [0.04] * 4,
                "positive": [4] * 4,
            }
        )
        self.assertEqual(classify(rows, 30), "GO")
        self.assertEqual(classify(rows, 29), "INCONCLUSIVE")
        rows.loc[2, "gain"] = 0
        self.assertEqual(classify(rows, 30), "INCONCLUSIVE")
        rows.loc[0, ["upper", "gain"]] = [0.002, 0.001]
        self.assertEqual(classify(rows, 30), "NO-GO")
