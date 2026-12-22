"""Budgeted service selection. Labels enter only offline targets and scoring."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .replay import probability_loss


def loss(env, p):
    return float(
        probability_loss(env.cohort.labels[env.patient], p, env.positive_weight)
    )


def value_data(env, indices, seed, first=None, samples=4):
    """Estimate returns relative to stopping. The second choice uses visible state only."""
    rng = np.random.default_rng(seed)
    for i in indices:
        valid = np.flatnonzero(env.cohort.available[i])
        if not len(valid):
            continue
        for _ in range(samples):
            obs, _ = env.reset(options={"patient": i})
            n = rng.integers(min(env.budget, len(valid)))
            for a in rng.choice(valid, n, replace=False):
                obs = env.step(int(a))[0]
            before = loss(env, env.probability)
            actions = np.flatnonzero(env.action_masks()[:-1])
            action = int(rng.choice(actions))
            next_obs, _, done, _, _ = env.step(action)
            cost = env.call_cost
            if first is not None and not done:
                second = int(scores(first, next_obs, env.action_masks()).argmax())
                if second != env.stop:
                    env.step(second)
                    cost += env.call_cost
            yield obs, action, before - loss(env, env.probability) - cost


def fit_values(env, indices, seed, first=None, samples=4):
    x, a, y = zip(*value_data(env, indices, seed, first, samples))
    x = torch.as_tensor(np.stack(x), dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, env.stop))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    actions = torch.tensor(a)
    for _ in range(12):
        for idx in torch.randperm(len(x)).split(128):
            pred = net(x[idx])[torch.arange(len(idx)), actions[idx]]
            objective = (pred - y[idx]).square().mean()
            opt.zero_grad()
            objective.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, obs, mask):
    q = np.r_[net(torch.as_tensor(obs)).numpy(), 0.0]
    return np.where(mask, q, -np.inf)


@dataclass
class Solver:
    model: object
    value: object = None
    scale: float = 1.0
    planner: object = None

    @torch.no_grad()
    def __call__(self, env, obs):
        mask = env.action_masks()
        policy = self.model.policy
        tensor = policy.obs_to_tensor(obs)[0]
        dist = policy.get_distribution(tensor, action_masks=mask)
        logits = dist.distribution.logits[0].cpu().numpy().copy()
        if self.value is not None:
            logits[mask] += self.scale * scores(self.value, obs, mask)[mask]
        if self.planner is not None:
            bonus = self.planner(env, obs)
            valid = mask & np.isfinite(bonus)
            logits[valid] += self.scale * bonus[valid]
        return np.where(mask, logits, -np.inf)


def execute(env, i, solver, rule=None, force=False, capture=False):
    """One edit per workflow. All follow-up actions are recomputed from new observations."""
    obs, _ = env.reset(options={"patient": i})
    trace, edit = [], None
    while True:
        mask = env.action_masks()
        if not mask[:-1].any():
            reason = "budget" if env.calls == env.budget else "unavailable"
            break
        logits = solver(env, obs)
        base = int(logits.argmax())
        action = base
        if force and base == env.stop:
            action = int(logits[:-1].argmax())
        if rule and edit is None:
            action = rule.choose(env, logits, base)
            if action != base:
                edit = (obs, mask, action, base)
        p = float(env.probability)
        _, _, done, _, _ = result = env.step(action)
        step = {
            "action": "STOP" if action == env.stop else env.cohort.slots[action],
            "before": p,
            "after": float(env.probability),
            "remaining": env.budget - env.calls,
            "changed": action != base,
        }
        if capture or getattr(solver, "planner", None) is not None:
            world = getattr(solver, "planner", None) or solver
            forecast = getattr(world, "last", None)
            if forecast is not None and action != env.stop:
                pred, ig, q, mu, sd = forecast[:, action]
                step.update(
                    forecast_logit=float(mu),
                    forecast_sd=float(sd),
                    expected_risk=float(pred),
                    risk_residual=float(env.probability - pred),
                    information=float(ig),
                    plan_value=float(q) if np.isfinite(q) else None,
                )
        if capture:
            step["scores"] = {
                name: float(v)
                for name, v in zip((*env.cohort.slots, "STOP"), logits)
                if np.isfinite(v)
            }
        trace.append(step)
        if done:
            reason = (
                "stop"
                if action == env.stop
                else ("budget" if env.calls == env.budget else "unavailable")
            )
            break
        obs = result[0]
    return {
        "probability": float(env.probability),
        "calls": env.calls,
        "reason": reason,
        "trace": trace,
    }, edit
