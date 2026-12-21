"""Budgeted control policies for the cervical evidence-acquisition benchmark."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .replay import observed_features, probability_loss, random_states


def fit_random(cohort, seed):
    # Stable, uniformly random per-patient permutation avoids evaluation-order dependence.
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(cohort.slots)) for _ in cohort.ids]

    def choose(env, _observation):
        order = orders[env.patient]
        legal = order[env.action_masks()[order]]
        return legal[0] if legal.size else env.stop

    return choose


def fit_grouped_dime(cohort, reader, train, budget, config, seed):
    """Adapt DIME's observed-minus-acquired log-loss target to grouped evidence.

    The risk reader is frozen and actions are entire evidence groups. Use random
    acquisition states for training, in a strict matching-budget variant. See
    BENCHMARK.md for differences from the published implementation.
    """
    indices, seen = random_states(cohort, train, budget, config["masks_per_case"], seed)
    seen[1::config["masks_per_case"]] = False  # Include an initial state for every training case.
    eligible = seen.sum(axis=1) < budget
    indices, seen = indices[eligible], seen[eligible]
    count = len(cohort.slots)
    features = observed_features(cohort, indices, seen)
    p = reader.predict_proba(features)[:, 1]
    before = probability_loss(cohort.labels[indices], p, 1.0)
    design = np.column_stack([features, p, seen, cohort.available[indices]])
    legal = cohort.available[indices] & ~seen
    valid_slots = legal.any(axis=0)
    targets = np.zeros(legal.shape, dtype=np.float32)
    for slot in np.flatnonzero(valid_slots):
        valid = legal[:, slot]
        after = seen[valid].copy()
        after[:, slot] = True
        pred = reader.predict_proba(observed_features(cohort, indices[valid], after))[:, 1]
        targets[valid, slot] = before[valid] - probability_loss(cohort.labels[indices[valid]], pred, 1.0)
    scaler = StandardScaler()
    inputs = torch.tensor(scaler.fit_transform(design), dtype=torch.float32)
    targets_t = torch.from_numpy(targets)
    legal_t = torch.from_numpy(legal)
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(inputs.shape[1], 64), nn.ReLU(),
                              nn.Linear(64, count))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(30):
        for batch in np.array_split(rng.permutation(len(inputs)), max(1, int(np.ceil(len(inputs) / 128)))):
            mask = legal_t[batch]
            if not mask.any():
                continue
            error = (model(inputs[batch]) - targets_t[batch])[mask].square().mean()
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
    model.eval()

    def choose(env, _observation):
        allowed = np.flatnonzero(env.action_masks()[:-1])
        if not len(allowed):
            return env.stop
        trained = allowed[valid_slots[allowed]]
        if not len(trained):
            return allowed[0]
        features = observed_features(cohort, [env.patient], env.seen[None, :])[0]
        row = np.r_[features, env.probability, env.seen, env.cohort.available[env.patient]][None, :]
        with torch.no_grad():
            value = model(torch.tensor(scaler.transform(row), dtype=torch.float32))[0].numpy()
        return trained[value[trained].argmax()]

    return choose
