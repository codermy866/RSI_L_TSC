import unittest

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from rsi_tsc.curriculum import inspect_failures, mix_weights
from rsi_tsc.data import Cohort
from rsi_tsc.preference import update_preferences
from rsi_tsc.replay import CaseReplay


class SimpleReader:
    def predict_proba(self, features):
        # For the toy case, the last feature is the maximum visible OCT score.
        positive = np.where(features[:, -1] > 0, 0.8, 0.2)
        return np.c_[1 - positive, positive]


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.cohort = Cohort(np.array(["toy"]), np.array(["a"]), np.array([1]),
                             np.zeros((1, 1)), np.array([[[5.], [6.], [1.]]]),
                             np.array([[False, False, True]]),
                             ("text_1", "colpo_1", "oct_01"),
                             tuple(np.array([i]) for i in range(3)), "synthetic")
        self.config = {"positive_weight": 2.0, "call_cost": 0.025,
                       "max_probe_branches": 2, "minimum_net_gain": 0.02}

    def test_hidden_evidence_observable_only_after_call(self):
        env = CaseReplay(self.cohort, SimpleReader(), [0], 1, self.config)
        observed, _ = env.reset(seed=17)
        self.assertEqual(env.probability, 0.2)
        np.testing.assert_array_equal(env.action_masks(), [False, False, True, True])
        self.cohort.evidence[0, 2, 0] = 99
        new_observed, _ = env.reset(seed=17)
        np.testing.assert_array_equal(observed, new_observed)
        with self.assertRaises(ValueError):
            env.step(0)
        _, _, terminated, _, _ = env.step(2)
        self.assertTrue(terminated)
        self.assertEqual(env.calls, 1)
        self.assertEqual(env.probability, 0.8)

    def test_late_evidence_used_only_to_score_early_stop(self):
        env = CaseReplay(self.cohort, SimpleReader(), [0], 1, self.config)
        errors, gains, logs = inspect_failures(env, [0], lambda e, o: e.stop, 0.5, self.config, 17)
        self.assertEqual(errors[0], 1)
        self.assertGreater(gains[0], 0)
        self.assertEqual(logs[0]["best_probe"], "oct_01")
        self.assertTrue(logs[0]["recovered_at_threshold"])
        self.assertEqual(env.calls, 0)

    def test_sampling_weights_are_capped_and_include_other_cases(self):
        weights = mix_weights(np.array([1., 0., 0., 0.]), 0.5, 2)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertLessEqual(weights.max(), 0.5 + 1e-12)
        self.assertTrue(np.all(weights > 0))
        np.testing.assert_allclose(mix_weights(np.zeros(4), 0.5, 2), [0.25] * 4)

    def test_preference_uses_legal_pre_stop_state_and_moves_log_odds(self):
        env = CaseReplay(self.cohort, SimpleReader(), [0], 1, self.config)
        initial, _ = env.reset(seed=17)
        preferences = []
        inspect_failures(env, [0], lambda e, o: e.stop, 0.5, self.config, 17,
                         preferences=preferences)
        self.assertEqual(len(preferences), 1)
        observation, mask, action, gain = preferences[0]
        np.testing.assert_array_equal(observation, initial)
        np.testing.assert_array_equal(mask, [False, False, True, True])
        self.assertEqual(action, 2)
        self.assertGreater(gain, 0)
        model = MaskablePPO("MlpPolicy", env, device="cpu", seed=17, n_steps=8, batch_size=4)
        before = {name: value.clone() for name, value in model.policy.state_dict().items()}
        for examples, coefficient in [(preferences, 0.0), ([], 1.0)]:
            stats = update_preferences(model, examples, env.stop, coefficient)
            self.assertEqual(stats["preference_gradient_steps"], 0)
            for name, value in model.policy.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        stats = update_preferences(model, preferences, env.stop, 1.0)
        self.assertEqual(stats["preference_gradient_steps"], 1)
        self.assertGreater(stats["preference_log_odds_after"], stats["preference_log_odds_before"])
