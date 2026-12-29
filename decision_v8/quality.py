"""Reconstruct actions and validate the historical and precheck caches.

Additional ranking summaries are descriptive. They do not enter the gate.
"""

import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch

from decision_v3.data import load, sites
from decision_v6.model import folder, outcomes, predict6, scan

from .probe import R, cfg8, features, menu, summary


def history():
    # The published historical outcomes are not used to train any V8 learner.
    v5, v6, v7 = [Path(os.environ["R" + str(n)]) for n in [5, 6, 7]]
    comparisons = []
    for site, seed in itertools.product(sites, cfg8["seeds"]):
        g = pd.read_parquet(v5 / "private" / f"{site}_{seed}_fixed_4_2/eval.parquet")
        x = g.pivot(index="idx", columns="method", values="utility")
        u = x.joint - x.hidden
        f = pd.read_parquet(v6 / "private" / f"{site}_{seed}/A1/eval.parquet")
        t = f.pivot(index=["idx", "point"], columns="method", values="utility")
        delta = t.M6 - t.M1
        comparisons.append(
            [
                u.clip(lower=0).mean(),
                u.clip(upper=0).mean(),
                delta.clip(lower=0).mean(),
                delta.clip(upper=0).mean(),
            ]
        )
    avg = np.mean(comparisons, 0)
    np.testing.assert_allclose(
        avg, [0.09816943, -0.09808139, 0.131670, -0.145788], atol=1e-6
    )
    assert (v7 / "decision").read_text().strip() == "INCONCLUSIVE"
    gates = pd.read_csv(v7 / "gate.csv")
    pairs = pd.read_csv(v7 / "rank_reversal.csv").query(
        "adjusted and reader=='calibrated'"
    )
    assert len(pairs) == 10 and pairs.different.sum() == 6
    assert len(gates) == 30 and gates.holm.min() > 0.05
    return {
        "v5_positive": avg[0],
        "v5_negative": avg[1],
        "v6_positive": avg[2],
        "v6_negative": avg[3],
        "v7_min_holm": gates.holm.min(),
        "v7_decision": "INCONCLUSIVE",
    }


def run():
    raw = scan()
    # Exact row repetitions in frozen features are a separate proxy for pixel duplicates.
    counts = np.array(
        [10 - len(np.unique(point, axis=0)) for point in raw.reshape(-1, 10, 65)]
    ).reshape(935, 12)
    info = history()
    info.update(
        feature_repetitions=int(counts.sum()),
        affected_points=int((counts > 0).sum()),
        affected_patients=int((counts.sum(1) > 0).sum()),
    )
    cache = raw[:, :, :, :32]
    cache /= np.linalg.norm(cache, axis=3, keepdims=True).clip(1e-6)
    rows = []
    extras = []
    for o, s in itertools.product(sites, cfg8["seeds"]):
        c, split, _ = load(o, s)
        dest = folder(o, s)
        with np.load(dest / "A1.npz") as f:
            h = np.isin(f["i"], split["verify"])
            t = NS(**{k: f[k][h] for k in ("i", "k", "x", "p", "m", "f", "L")})
        pack = torch.load(dest / "A1.pt", weights_only=False)
        assert set(t.i) == set(split["verify"]) and not set(t.i) & set(split["test"])
        assert np.array_equal(t.x[:, :2], c.initial[t.i])
        assert np.all(t.x[:, 2:22] == c.available[t.i])
        assert np.all(t.x[:, 22:42] == t.m)
        assert np.all(t.x[:, 43:] == 0)
        assert np.all(t.L[:, 5:].sum(1) == 11) and t.L[:, 2:5].all()
        assert np.max(abs(t.f[:, 1:33] - cache[t.i, t.k - 8, 4])) < 2e-5
        scores = predict6(pack, t)
        q = [menu(np.where(t.L, scores[k], np.nan)) for k in ["M1", "M6"]]
        b, a = [v.argmax(1) for v in q]
        z = cache[t.i, t.k - 8]
        diff = abs(summary(z) - summary(z[:, ::-1])).max()
        assert diff < 1e-5
        extra = {}
        _C, H, action, default = features(t, pack, z, s, extra)
        assert np.array_equal(a, action) and np.array_equal(b, default)
        frame = pd.read_parquet(R / "private" / f"{o}_{s}.parquet")
        assert np.array_equal(t.i, frame.idx) and np.array_equal(a != b, frame.change)
        for mode, u in H.items():
            np.testing.assert_allclose(
                u, frame[[mode + "_" + k for k in ("sd", "flip", "abs")]], atol=2e-6
            )
        stop = (a == 2) | (b == 2)
        assert np.allclose(H["shared"][stop], H["independent"][stop], atol=1e-6)
        # Offline scoring after feature and action reconstruction.
        with np.load(dest / "A1.npz") as f:
            t.y = f["y"][h]
            t.after = f["after"][h]
            assert np.array_equal(t.y, c.labels[t.i])
            assert np.array_equal(np.isfinite(t.after), t.L)
        truth = menu(outcomes(t))
        r = np.arange(len(a))
        delta = truth[r, a] - truth[r, b]
        np.testing.assert_allclose(delta, frame.delta)
        np.testing.assert_allclose((-delta).clip(0), frame.harm)
        np.testing.assert_array_equal(delta < 0, frame.error)
        paid = (a != b) & ~stop
        rows.append(
            {
                "outer": o,
                "seed": s,
                "states": len(a),
                "switches": (a != b).sum(),
                "two_paid": paid.sum(),
                "permutation_max": diff,
            }
        )
        extras.append(
            pd.DataFrame(
                {
                    **extra,
                    "idx": t.i,
                    "site": c.centers[t.i],
                    "seed": s,
                    "changed": a != b,
                    "paid": paid,
                    "repeat": counts[t.i, t.k - 8] > 0,
                    "shared_flip": H["shared"][:, 1],
                    "independent_flip": H["independent"][:, 1],
                }
            )
        )
    pd.DataFrame(rows).to_csv(R / "checks.csv", index=False)
    d = pd.concat(extras, ignore_index=True)
    info["switch_states_with_repeated_features"] = int((d.changed & d.repeat).sum())
    info["paid_switch_patients"] = int(d.loc[d.paid, "idx"].nunique())
    for scope, mask in [("all", np.ones(len(d), bool)), ("paid_switch", d.paid)]:
        g = (
            d[mask]
            .groupby(["site", "idx", "seed"])
            .mean(numeric_only=True)
            .groupby(level=[0, 1])
            .mean()
        )
        if scope == "all":
            # A same-action independent draw is not a switch. Only report pairwise reversals for distinct actions.
            g = g.drop(columns=["shared_flip", "independent_flip"])
        g.groupby(level=0).mean().reset_index().to_csv(
            R / f"rank_{scope}.csv", index=False
        )
    (R / "history.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run()
