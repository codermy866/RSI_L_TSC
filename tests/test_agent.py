import tempfile
import unittest
from pathlib import Path

import numpy as np

from rsi_tsc.agent import partition
from rsi_tsc.data import load_cohort, load_settings, make_demo
from rsi_tsc.improver import POOL, Rule, compare
from rsi_tsc.replay import CaseReplay, fit_reader
from rsi_tsc.solver import execute


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_settings("configs/agent6.json")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.jsonl"
            make_demo(f)
            c = load_cohort(f, cfg)
        cls.parts = partition(c, "sim-center-1", 17, cfg)
        train = cls.parts["train"]
        cls.env = CaseReplay(c, fit_reader(c, train, 4, 3, 17), train, 4, cfg)
        cls.i = next(
            i
            for i in train
            if c.available[i, c.groups[1]].any()
            and c.available[i, c.groups[2]].sum() >= 4
        )

    def test_split(self):
        all_ids = np.concatenate(list(self.parts.values()))
        np.testing.assert_array_equal(
            np.sort(all_ids), np.arange(len(self.env.cohort.ids))
        )
        self.assertEqual(self.env.stop, 20)

    def test_hidden(self):
        e = self.env
        obs, _ = e.reset(options={"patient": self.i})
        old = e.cohort.evidence[self.i].copy()
        try:
            e.cohort.evidence[self.i] += 10
            np.testing.assert_equal(obs, e.observation())
        finally:
            e.cohort.evidence[self.i] = old

    def test_edits(self):
        def policy(e, obs):
            return np.where(e.action_masks(), np.r_[np.arange(e.stop), -1], -np.inf)

        for rule in POOL:
            row, _ = execute(self.env, self.i, policy, rule)
            calls = [s["action"] for s in row["trace"] if s["action"] != "STOP"]
            self.assertEqual(len(set(calls)), row["calls"])
            self.assertLessEqual(row["calls"], 4)
        row, edit = execute(self.env, self.i, policy, Rule("replace", 1))
        self.assertIsNotNone(edit)
        self.assertTrue(row["trace"][-1]["action"].startswith("colpo"))
        self.assertEqual(row["reason"], "budget")
        stop = lambda e, obs: np.where(e.action_masks(), np.arange(e.stop + 1), -np.inf)
        row, _ = execute(self.env, self.i, stop, Rule("continue", 2))
        self.assertEqual((row["calls"], row["reason"]), (1, "stop"))

    def test_null_gain(self):
        arm = [({"probability": 0.5, "calls": 1}, None)]
        self.assertEqual(compare(self.env, [self.i], arm, arm, 0.5)[0], 0)

    def test_preference_updates_policy(self):
        import torch
        from sb3_contrib import MaskablePPO

        from rsi_tsc.improver import teach
        from rsi_tsc.solver import Solver

        torch.set_num_threads(1)
        e = self.env
        model = MaskablePPO(
            "MlpPolicy", e, device="cpu", seed=17, n_steps=16, batch_size=8
        )
        solver = Solver(model)
        obs, _ = e.reset(options={"patient": self.i})
        mask = e.action_masks()
        a = int(np.flatnonzero(mask)[0])
        before = solver(e, obs)
        teach(model, [(obs, mask, a, e.stop, 0.5)])
        after = solver(e, obs)
        self.assertGreater(after[a] - after[e.stop], before[a] - before[e.stop])
