"""Structured, non-LLM workflow learner. All updates use source patients."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .replay import probability_loss
from .solver import execute


@dataclass(frozen=True)
class Rule:
    stage: str
    group: int

    def choose(self, env, logits, base):
        if self.stage == "truncate":
            return env.stop if env.calls == env.budget - 1 else base
        if self.stage == "continue":
            if base != env.stop:
                return base
        elif base == env.stop or env.budget - env.calls != (
            2 if self.stage == "replan" else 1
        ):
            return base
        slots = env.cohort.groups[self.group]
        best = slots[logits[slots].argmax()]
        return int(best) if np.isfinite(logits[best]) else base


POOL = [
    Rule(stage, group)
    for stage in ("replace", "replan", "continue")
    for group in range(3)
] + [Rule("truncate", -1)]


def play(env, indices, solver, rule=None):
    return [execute(env, i, solver, rule) for i in indices]


def compare(env, indices, baseline, candidate, penalty):
    """Paired improvement over incumbent, including patients without triggers."""
    y = env.cohort.labels[indices]
    centers = env.cohort.centers[indices]

    def utility(batch):
        p = np.array([row["probability"] for row, _ in batch])
        cost = np.array([row["calls"] for row, _ in batch]) * env.call_cost
        return -probability_loss(y, p, env.positive_weight) - cost

    delta = utility(candidate) - utility(baseline)
    site = [delta[centers == c].mean() for c in np.unique(centers)]
    return float(np.mean(site) - penalty * np.std(site)), delta


def teach(model, pairs):
    if not pairs:
        return
    obs, masks, win, lose, weight = zip(*pairs)
    policy = model.policy
    tensor = policy.obs_to_tensor(np.stack(obs))[0]
    dist = policy.get_distribution(tensor, action_masks=np.stack(masks))
    margin = dist.log_prob(torch.tensor(win)) - dist.log_prob(torch.tensor(lose))
    objective = (
        torch.as_tensor(weight, dtype=margin.dtype) * F.softplus(-margin)
    ).mean()
    policy.optimizer.zero_grad()
    objective.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), model.max_grad_norm)
    policy.optimizer.step()


def evolve(
    env,
    solver,
    discover,
    verify,
    confirm,
    rounds,
    k,
    penalty,
    learn,
    train_solver,
    min_gain,
    lm=None,
    correct_world=False,
):
    # Learn an additive correction to discovery scores from out-of-sample errors.
    correction = np.zeros(len(POOL))
    visits = np.zeros(len(POOL))
    memory = None
    for t in range(1, rounds + 1):
        raw = play(env, discover, solver)
        feedback = None
        if correct_world:
            feedback = solver.planner.correct(env, raw)
            raw = play(env, discover, solver)
        proposals = [play(env, discover, solver, r) for r in POOL]
        gains = np.array(
            [compare(env, discover, raw, batch, penalty)[0] for batch in proposals]
        )
        rank = gains + correction
        if lm is not None:
            with torch.no_grad():
                rank = lm.logits(gains).cpu().numpy()
        active = [
            j
            for j in np.argsort(-rank)
            if any(edit is not None for _, edit in proposals[j])
        ]
        shortlist = list(map(int, active[:k]))
        bare = play(env, verify, solver)
        scores = {}
        for j in shortlist:
            scores[j] = compare(
                env, verify, bare, play(env, verify, solver, POOL[j]), penalty
            )[0]
            if learn and lm is None:
                visits[j] += 1
                correction[j] += (scores[j] - gains[j] - correction[j]) / visits[j]
        lm_updated = bool(lm is not None and learn and lm.update(gains, scores))
        best = max(scores, key=scores.get) if scores else None
        winner = POOL[best] if best is not None and scores[best] > 0 else None
        reference = play(env, confirm, solver)
        choices = [None, memory, winner]
        results = [reference] + [
            play(env, confirm, solver, rule) for rule in choices[1:]
        ]
        values = [
            compare(env, confirm, reference, batch, penalty)[0] for batch in results
        ]
        chosen = int(np.argmax(values))
        memory = choices[chosen]
        pairs = []
        if memory is not None:
            batch = proposals[POOL.index(memory)]
            _, delta = compare(env, discover, raw, batch, penalty)
            for (_, edit), gain in zip(batch, delta):
                if edit is not None and gain > min_gain:
                    pairs.append((*edit, float(gain)))
        if train_solver:
            teach(solver.model, pairs)
        yield (
            memory,
            {
                "round": t,
                "world_feedback": feedback,
                "lm_updated": lm_updated,
                "rank": rank.tolist(),
                "discovery": gains.tolist(),
                "verification": scores,
                "confirmation": values,
                "correction": correction.tolist(),
                "selected": POOL.index(memory) if memory else None,
                "preference_pairs": len(pairs),
                "updated": bool(train_solver and pairs),
            },
        )
