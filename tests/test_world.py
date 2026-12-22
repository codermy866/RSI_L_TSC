import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rsi_tsc.data import load_cohort, load_settings, make_demo
from rsi_tsc.replay import CaseReplay, fit_reader
from rsi_tsc.solver import execute
from rsi_tsc.world import Planner, fit_world


class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cfg = load_settings("configs/agent6.json")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "demo"
            make_demo(f, per_center=10)
            c = load_cohort(f, cfg)
        train = np.arange(30)
        cls.env = CaseReplay(c, fit_reader(c, train, 4, 5, 17), train, 4, cfg)
        net, scale, support, _ = fit_world(
            cls.env, train, np.arange(30, 40), 17, "cpu", 2, 4
        )
        cls.one = Planner(net, scale, support, 1, 17, 8)
        cls.two = Planner(net, scale, support, 2, 17, 8)

    def test_no_future_or_label_in_scores(self):
        e = self.env
        e.reset(options={"patient": 42})
        a = int(np.flatnonzero(e.action_masks()[:-1])[0])
        e.step(a)
        before = self.two(e, None)
        old = e.cohort.evidence[42].copy()
        try:
            e.cohort.evidence[42, ~e.seen] = 999.0
            e.cohort.labels[42] ^= 1
            e._single_state_scores.clear()
            e._world_cache.clear()
            np.testing.assert_allclose(self.two(e, None), before)
            self.assertTrue(np.isneginf(before[a]))
        finally:
            e.cohort.evidence[42] = old
            e.cohort.labels[42] ^= 1
            e._single_state_scores.clear()
            e._world_cache.clear()

    def test_horizon_and_masks(self):
        e = self.env
        e.reset(options={"patient": 41})
        first = self.one(e, None)
        second = self.two(e, None)
        self.assertTrue((second >= first).all())
        self.assertTrue(np.isneginf(second[~e.action_masks()]).all())
        for _ in range(3):
            e.step(int(np.flatnonzero(e.action_masks()[:-1])[0]))
        np.testing.assert_allclose(self.one(e, None), self.two(e, None))

    def test_real_reader_and_feedback(self):
        import copy

        e = self.env
        solver = copy.copy(self.two)
        row, edit = execute(e, 42, solver, force=True, capture=True)
        self.assertEqual(row["calls"], 4)
        self.assertAlmostEqual(row["probability"], e.predict(42, e.seen[None])[0])
        previous = solver.scale.clone()
        feedback = solver.correct(e, [(row, edit)])
        self.assertEqual(sum(feedback["count"]), 4)
        self.assertTrue(torch.equal(previous, self.two.scale))
        self.assertTrue(torch.isfinite(solver.scale).all())
