"""Shared retrospective environment, outcome reader and service baselines."""
from dataclasses import dataclass
from itertools import permutations

import gymnasium as gym
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def observed_features(cohort, indices, seen):
    """Only selected evidence enters the prediction or policy observation."""
    evidence = cohort.evidence[indices]
    features = [cohort.initial[indices]]
    for group in cohort.groups:
        visible = seen[:, group, None]
        count = visible.sum(axis=1)
        values = evidence[:, group, :]
        total = np.where(visible, values, 0).sum(axis=1)
        largest = np.where(visible, values, -np.inf).max(axis=1)
        features.extend([count, total / np.maximum(count, 1), np.where(count > 0, largest, 0)])
    return np.concatenate(features, axis=1).astype(np.float32)


def random_states(cohort, indices, budget, count, seed):
    rng = np.random.default_rng(seed)
    cases = np.repeat(indices, count)
    seen = np.zeros((cases.size, len(cohort.slots)), dtype=bool)
    for row, patient in enumerate(cases):
        candidates = np.flatnonzero(cohort.available[patient])
        size = min(budget, len(candidates))
        if row % count == 0:
            seen[row, candidates] = True  # Expose full evidence for the descriptive reference.
        else:
            seen[row, rng.choice(candidates, rng.integers(size + 1), replace=False)] = True
    return cases, seen


def fit_reader(cohort, train, budget, samples, seed):
    patients, seen = random_states(cohort, train, budget, samples, seed)
    reader = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    reader.fit(observed_features(cohort, patients, seen), cohort.labels[patients])
    return reader


def probability_loss(labels, probability, positive_weight):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.where(labels == 1, -positive_weight * np.log(probability), -np.log1p(-probability))


@dataclass
class Episode:
    probability: float
    actions: list
    seen: np.ndarray
    stopped: bool


class CaseReplay(gym.Env):
    def __init__(self, cohort, reader, indices, budget, config):
        super().__init__()
        self.cohort = cohort
        self.reader = reader
        self._single_state_scores = {}
        self.indices = np.asarray(indices, dtype=int)
        self.weights = None
        self.budget = budget
        self.positive_weight = config["positive_weight"]
        self.call_cost = config["call_cost"]
        self.stop = len(cohort.slots)
        self.action_space = gym.spaces.Discrete(self.stop + 1)
        state_dim = cohort.initial.shape[1] + 3 * (1 + 2 * cohort.evidence.shape[2])
        # Preserve point-level observations as well as the shared reader's pooled view.
        state_dim += self.stop * (2 + cohort.evidence.shape[2]) + 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(state_dim,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "patient" in options:
            self.patient = int(options["patient"])
        else:
            self.patient = int(self.np_random.choice(self.indices, p=self.weights))
        self.seen = np.zeros(self.stop, dtype=bool)
        self.calls = 0
        self.done = False
        self.probability = self.predict(self.patient, self.seen[None, :])[0]
        return self.observation(), {}

    def predict(self, patient, seen):
        if len(seen) == 1:
            key = (int(patient), seen[0].tobytes())
            if key not in self._single_state_scores:
                features = observed_features(self.cohort, [patient], seen)
                self._single_state_scores[key] = self.reader.predict_proba(features)[:, 1]
            return self._single_state_scores[key]
        indices = np.full(len(seen), patient)
        return self.reader.predict_proba(observed_features(self.cohort, indices, seen))[:, 1]

    def observation(self):
        features = observed_features(self.cohort, [self.patient], self.seen[None, :])[0]
        units = np.where(self.seen[:, None], self.cohort.evidence[self.patient], 0)
        return np.concatenate([features, units.ravel(), self.seen, self.cohort.available[self.patient],
                               [self.probability, (self.budget - self.calls) / self.budget]]
                              ).astype(np.float32)

    def action_masks(self):
        available = self.cohort.available[self.patient] & ~self.seen
        if self.calls >= self.budget or self.done:
            available[:] = False
        return np.r_[available, True]

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before starting a new case.")
        if not self.action_space.contains(action) or not self.action_masks()[action]:
            raise ValueError(f"Unavailable service action: {action}")
        reward = 0.0
        stopped = action == self.stop
        if not stopped:
            self.seen[action] = True
            self.calls += 1
            reward -= self.call_cost
            self.probability = self.predict(self.patient, self.seen[None, :])[0]
        self.done = stopped or not self.action_masks()[:-1].any()
        if self.done:
            reward -= float(probability_loss(self.cohort.labels[self.patient],
                                             self.probability, self.positive_weight))
        return self.observation(), reward, self.done, False, {"stopped": stopped}


def run_case(env, patient, policy, *, on_stop=None):
    observation, _ = env.reset(options={"patient": patient})
    actions = []
    done = False
    while not done:
        action = int(policy(env, observation))
        if action == env.stop and on_stop is not None:
            on_stop(observation.copy(), env.action_masks(), env.budget - env.calls)
        observation, _, done, _, info = env.step(action)
        if action != env.stop:
            actions.append(action)
    return Episode(float(env.probability), actions, env.seen.copy(), info["stopped"])


def fixed_policy(cohort, ordering):
    ordered_slots = np.concatenate([cohort.groups[group] for group in ordering])

    def choose(env, _observation):
        mask = env.action_masks()
        return next((slot for slot in ordered_slots if mask[slot]), env.stop)

    return choose


def fixed_candidates(cohort):
    return [fixed_policy(cohort, ordering) for ordering in permutations(range(3))]


def fit_greedy(cohort, reader, train, budget, config, seed):
    """Predict one-call net gain using only information available before a call."""
    indices, seen = random_states(cohort, train, budget, config["masks_per_case"], seed)
    usable = seen.sum(axis=1) < budget
    indices, seen = indices[usable], seen[usable]
    features = observed_features(cohort, indices, seen)
    before = reader.predict_proba(features)[:, 1]
    labels = cohort.labels[indices]
    losses = probability_loss(labels, before, config["positive_weight"])
    design = np.column_stack([features, before, seen, cohort.available[indices]])
    predictors = {}
    for slot in range(len(cohort.slots)):
        valid = cohort.available[indices, slot] & ~seen[:, slot]
        if not valid.any():
            continue
        updated = seen[valid].copy()
        updated[:, slot] = True
        after = reader.predict_proba(observed_features(cohort, indices[valid], updated))[:, 1]
        gain = losses[valid] - probability_loss(labels[valid], after, config["positive_weight"])
        predictors[slot] = make_pipeline(StandardScaler(), Ridge(alpha=20)).fit(design[valid], gain)

    def choose(env, _observation):
        mask = env.action_masks()
        observed = observed_features(cohort, [env.patient], env.seen[None, :])[0]
        features = np.r_[observed, env.probability, env.seen, env.cohort.available[env.patient]][None, :]
        gains = [(float(model.predict(features)[0]), slot) for slot, model in predictors.items()
                 if mask[slot]]
        if not gains:
            return env.stop
        gain, slot = max(gains, key=lambda pair: pair[0])
        return slot if gain > config["call_cost"] else env.stop

    return choose
