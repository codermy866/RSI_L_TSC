"""Frozen actions, algebraic controls and retrospective scoring kept separate."""

import numpy as np


def paid_shift(x, c):
    out = x.copy()
    out[..., :2] += np.asarray(c)[..., None]
    return out


def recenter(f, b, alpha):
    shift = (f - b)[..., :2] @ np.array([alpha, 1 - alpha])
    return paid_shift(f, -shift)


def macro(x, site):
    return np.mean([x[site == s].mean(0) for s in np.unique(site)], 0)


def calibration(scores, q, site):
    out = {}
    for name in ["B", "F"]:
        pred = scores[name]
        k = pred[:, :2].argmax(1)
        r = np.arange(len(k))
        out[name] = float(macro(q[r, k] - pred[r, k], site))
    out["static"] = int(macro(q, site).argmax())
    return out


def act(gate, rank):
    return np.where(gate.argmax(1) == 2, 2, rank[:, :2].argmax(1))


def plan(scores, fit, price):
    b, f = scores["B"], scores["F"]
    bc, fc = paid_shift(b, fit["B"]), paid_shift(f, fit["F"])
    refs = dict(
        B=b,
        F=f,
        Bc=bc,
        Fc=fc,
        absolute=scores["absolute"],
        slots=recenter(f, b, 11 / 14),
        equal=recenter(f, b, 0.5),
        plus=paid_shift(f, price),
        minus=paid_shift(f, -price),
    )
    actions = {k: act(x, x) for k, x in refs.items()}
    for name, k in [("static", fit["static"]), ("stop", 2), ("oct", 0), ("colpo", 1)]:
        actions[name] = np.full(len(f), k)
    for name, x, y in [("BF", b, f), ("FB", f, b), ("BcFc", bc, fc), ("FcBc", fc, bc)]:
        actions[name] = act(x, y)
    for k in ["Fc", "slots", "equal", "plus", "minus"]:
        np.testing.assert_array_equal(refs[k][:, :2].argmax(1), f[:, :2].argmax(1))
    return actions, refs


def match(ids, blind, action):
    # Conditional uniform allocation, exact marginal probabilities. No outcomes.
    _, group = np.unique(ids * 3 + blind, return_inverse=True)
    counts = np.zeros((group.max() + 1, 3))
    np.add.at(counts, (group, action), 1)
    probs = (counts / counts.sum(axis=1, keepdims=True))[group]
    np.testing.assert_allclose(probs.sum(0), counts.sum(0), atol=1e-9)
    return probs


def factors(u, suffix=""):
    b, f = "B" + suffix, "F" + suffix
    gate = ((u[f + b] - u[b]) + (u[f] - u[b + f])) / 2
    rank = ((u[b + f] - u[b]) + (u[f] - u[f + b])) / 2
    np.testing.assert_allclose(gate + rank, u[f] - u[b], atol=1e-12)
    return gate, rank


def evaluate(q, actions, ids, price):
    out = {}
    u = {}
    a = actions["B"]
    probs = {k: np.eye(3)[x] for k, x in actions.items()}
    for k in ("F", "Fc"):
        probs["matched_" + k] = match(ids, a, actions[k])
    probs["oracle"] = np.eye(3)[q.argmax(1)]
    for k, p in probs.items():
        v = (q * p).sum(1)
        u[k] = v
        d = q - q[np.arange(len(q)), a, None]
        vals = dict(
            utility=v,
            oct=p[:, 0],
            colpo=p[:, 1],
            pay=1 - p[:, 2],
            switch=1 - p[np.arange(len(a)), a],
            cost=price * (1 - p[:, 2]),
            benefit=(p * d.clip(0)).sum(1),
            harm=(p * (-d).clip(0)).sum(1),
            regret=q.max(1) - v,
        )
        np.testing.assert_allclose(
            v - u["B"], vals["benefit"] - vals["harm"], atol=1e-12
        )
        out.update({k + "__" + key: z for key, z in vals.items()})
    for k in ("F", "Fc"):
        p = probs["matched_" + k]
        out[k + "_support"] = (p.max(1) < 1).astype(float)
        for col in ["pay", "switch", "oct", "colpo"]:
            for z in [k]:
                key = z + "__" + col
                g = np.bincount(ids, weights=out[key] - out["matched_" + key])
                assert abs(g).max() < 1e-9
    for suffix in ["", "c"]:
        g, r = factors(u, suffix)
        out["gate_component" + suffix] = g
        out["rank_component" + suffix] = r
        b, f = "B" + suffix, "F" + suffix
        out["gate_at_blind_rank" + suffix] = u[f + b] - u[b]
        out["rank_at_blind_gate" + suffix] = u[b + f] - u[b]
        out["gate_at_feedback_rank" + suffix] = u[f] - u[b + f]
        out["rank_at_feedback_gate" + suffix] = u[f] - u[f + b]
    for k in ("slots", "equal", "plus", "minus", "Fc"):
        out["changed_" + k] = (actions["F"] != actions[k]).astype(float)
    return out
