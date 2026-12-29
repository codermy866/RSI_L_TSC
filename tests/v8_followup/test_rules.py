import unittest

import numpy as np

from decision_followup.rules import (
    act,
    calibration,
    evaluate,
    macro,
    match,
    paid_shift,
    plan,
)
from decision_followup.sampling import TRIPLES, centers


class Checks(unittest.TestCase):
    def test_anchor(self):
        f = np.array([[-0.01, -0.1, 0.0], [0.001, 0.02, 0.0]])
        alt = paid_shift(f, 0.025)
        np.testing.assert_array_equal(act(f, f), [2, 1])
        np.testing.assert_array_equal(act(alt, alt), [0, 1])
        np.testing.assert_allclose(np.diff(f[:, :2]), np.diff(alt[:, :2]))
        np.testing.assert_array_equal(alt[:, 2], 0)

    def test_products(self):
        self.assertEqual(len(set(TRIPLES)), 120)
        w = np.zeros((8, 4, 3))
        w[:, :, :2] = np.random.default_rng(1).normal(size=(8, 4, 2))
        a = np.array([0, 1, 2, 1])
        b = np.array([1, 0, 0, 2])
        out = centers(w, np.zeros((4, 3)), a, b, np.zeros(4))
        np.testing.assert_allclose(
            out["equal_sd"][:2] ** 2, out["shared_sd"][:2] ** 2 / 2
        )
        np.testing.assert_allclose(out["full_sd"][2:], out["shared_sd"][2:])
        self.assertGreater(abs(out["full_sd"][0] - out["shared_sd"][0]), 0.0001)

    def test_outcome_independent_match(self):
        ids = np.array([2, 2, 2, 3])
        b = np.array([1, 1, 2, 1])
        a = np.array([0, 1, 0, 2])
        p = match(ids, b, a)
        np.testing.assert_array_equal(
            p, [[0.5, 0.5, 0], [0.5, 0.5, 0], [1, 0, 0], [0, 0, 1]]
        )
        self.assertEqual(p[np.arange(4), b].sum(), (b == a).sum())

    def test_cost_and_paths(self):
        b = np.array([[1, 2, 0], [-1, -1, 0], [1, 0, 0]], float)
        f = np.array([[2, 1, 0], [1, -1, 0], [-1, -1, 0]], float)
        scores = {"F": f, "B": b, "absolute": b}
        fit = calibration(scores, b, np.array([0, 0, 1]))
        self.assertEqual(fit["B"], 0)
        self.assertAlmostEqual(fit["F"], 0.25)
        a, _ = plan(scores, fit, 0.025)
        out = evaluate(b, a, np.arange(3), 0.025)
        np.testing.assert_allclose(
            out["gate_component"] + out["rank_component"], [-1, -1, -1]
        )
        np.testing.assert_array_equal(out["BF__pay"], out["B__pay"])
        self.assertEqual(macro(np.array([1, 1, 7]), np.array([1, 1, 2])), 4)
