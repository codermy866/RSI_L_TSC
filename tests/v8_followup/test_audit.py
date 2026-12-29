import unittest

import numpy as np
import pandas as pd

from decision_followup.replication import decompose, fixed_gate
from decision_followup.stats import collapse
from decision_v7.study import holm


class AuditChecks(unittest.TestCase):
    def test_logistic(self):
        for w in (1, 2):
            p = np.array([[0.1], [0.8]])
            r = np.array([[0.35, 0.1], [0.85, 0.6]])
            y = np.array([[1], [0]])
            d, c, g = decompose(p, r, y, w)
            np.testing.assert_allclose(g[0, 0], w * np.log(3.5))
            np.testing.assert_allclose(g[1, 1], np.log(2))
            self.assertTrue((c >= -1e-12).all())
            np.testing.assert_allclose(d - c, g, atol=1e-12)

    def test_paired(self):
        x = pd.DataFrame(
            {
                "site": ["a"] * 4,
                "idx": [1, 1, 1, 2],
                "seed": [17, 17, 29, 17],
                "v": [1, 3, 8, 1],
            }
        )
        d = collapse(x, ["v"])
        self.assertAlmostEqual(d.v.mean(), 3)

    def test_rank(self):
        b = np.tile([1, 0, 0], (4, 1))
        f = np.array([[2, 1, 0], [1, 2, 0], [-1, -1, 0], [1, 2, 0]], float)
        v = fixed_gate(np.array([1, 1, 1, 2]), b, f)
        for d in v:
            np.testing.assert_array_equal(d[:, 2], [0, 0, 1, 0])
        np.testing.assert_array_equal(v[-1][:, 0], [0.5, 0.5, 0, 0])

    def test_holm(self):
        np.testing.assert_allclose(
            holm([0.09, 0.04, 0.01, 0.7]), [0.18, 0.12, 0.04, 0.7]
        )
