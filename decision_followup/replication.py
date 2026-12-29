"""Post hoc replication with a fixed continuation mask. No parameter fitting."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from decision_v6.model import (
    reader,
    states,
    folder,
    predict6,
    probability_loss,
    scan,
    empty,
)
from decision_v7.study import holm
from decision_v8.probe import menu
from .replay import P, cfg, jobs, sites, bank, sha, fields, signature
from .rules import match, act
from decision_v3.data import load
from .stats import estimate, collapse, write

checks = ["vs_blind", "vs_colpo", "vs_oct", "vs_matched"]
cache = P / "rank"


def excluded():
    return np.unique(
        np.concatenate(
            [
                pd.read_parquet(
                    P / f"{o}_{s}" / "confirm.parquet", columns=["idx"]
                ).idx.values
                for o, s in jobs
            ]
        )
    )


def decompose(p, r, y, weight):
    # Exact logit-space identity, never evaluated as a policy input.
    w = 1 + (weight - 1) * y
    d = logit(r) - logit(p)
    direction = w * (y - p) * d
    cost = w * (np.logaddexp(0, logit(r)) - np.logaddexp(0, logit(p)) - p * d)
    gain = probability_loss(y, p, weight) - probability_loss(y, r, weight)
    assert np.nanmin(cost) > -1e-12
    np.testing.assert_allclose(direction - cost, gain, atol=1e-11)
    return direction, cost, gain


def components(e, t):
    y = t.y
    p0 = e.predict(t.i, empty(t.i))
    out = {"positive": y}
    for name, p, r in [
        ("first_oct", p0[:, None], t.p[:, None]),
        ("second_oct", t.p[:, None], t.after[:, 5:][t.L[:, 5:]].reshape(len(y), 11)),
        ("second_colpo", t.p[:, None], t.after[:, 2:5]),
    ]:
        for k in [1, 2]:
            u = decompose(p, r, y[:, None], k)
            for stat, m in zip(["direction", "curvature", "gross"], u):
                out[f"{name}__{k}__{stat}"] = m.mean(axis=1)
    return out


def fixed_gate(ids, b, f):
    a = f.argmax(1)
    old = b.argmax(1)
    mask = a != 2
    paid_reorder = match(ids * 2 + mask.astype(int), old, a)
    assert np.allclose(paid_reorder[:, 2], ~mask)
    np.testing.assert_allclose(
        paid_reorder[np.arange(len(a)), old].sum(), (a == old).sum()
    )
    return [
        np.eye(3)[choice]
        for choice in [a, act(f, b), np.where(mask, 1, 2), np.where(mask, 0, 2)]
    ] + [paid_reorder]


def rep_sig(o, s, ban):
    return hashlib.sha256(
        (
            sha(Path(__file__))
            + signature(o, s)
            + sha(Path("configs/v8_followup/replication.json"))
        ).encode()
        + ban.tobytes()
    ).hexdigest()


def process(o, s, frames, ban):
    path = cache / f"{o}_{s}.parquet"
    stamp = path.with_suffix(".json")
    sig = rep_sig(o, s, ban)
    if stamp.exists():
        assert json.loads(stamp.read_text()) == [sig, sha(path)]
        return
    e, y = reader(o, s)
    pack = torch.load(folder(o, s) / "A1.pt", weights_only=False, map_location="cuda:0")
    away = np.setdiff1d(np.r_[e.s["discover"], e.s["cal"]], ban)
    assert not np.isin(away, ban).any()
    pieces = []
    for role, ids in [("confirm", e.s["confirm"]), ("replication", away)]:
        assert (e.groups[ids] == 3).all() and not np.isin(
            ids, np.r_[e.s["test"], e.s["train"], e.s["verify"]]
        ).any()
        t = states(e, ids, "A1", frames)
        assert (e.c.labels == -1).all() and (t.m.sum(1) == 1).all()
        assert t.L[:, 2:5].all() and (t.L[:, 5:].sum(1) == 11).all()
        scores = predict6(pack, t)
        b, f = [menu(np.where(t.L, scores[k], np.nan)) for k in ["M1", "M6"]]
        assignments = fixed_gate(t.i, b, f)
        q = bank(e, t, y)
        u = [(q * p).sum(1) for p in assignments]
        data = {k: u[0] - r for k, r in zip(checks, u[1:])}
        data["support"] = (assignments[-1].max(1) < 1).astype(float)
        data["pay"] = 1 - assignments[0][:, 2]
        if role == "confirm":
            ref = pd.read_parquet(P / f"{o}_{s}" / "confirm.parquet")
            np.testing.assert_array_equal(ref.idx, t.i)
            np.testing.assert_allclose(
                data["vs_blind"], ref.rank_at_feedback_gate, atol=1e-10
            )
            data.update(components(e, t))
            for name in ["first_oct", "second_oct", "second_colpo"]:
                np.testing.assert_allclose(
                    data[name + "__2__gross"], ref[name + "_gross"], atol=1e-10
                )
        pieces.append(pd.DataFrame({**fields(e, t, o, s), **data, "role": role}))
    tmp = path.with_suffix(".tmp")
    pd.concat(pieces).to_parquet(tmp, index=False)
    tmp.replace(path)
    stamp.write_text(json.dumps([sig, sha(path)]))
    print(o, s, len(pieces[1]), flush=True)


def summarize(ban):
    frames = []
    for o, s in jobs:
        path = cache / f"{o}_{s}.parquet"
        assert json.loads(path.with_suffix(".json").read_text()) == [
            rep_sig(o, s, ban),
            sha(path),
        ]
        z = pd.read_parquet(path)
        assert z.groupby("idx").size().eq(12).all() and o not in z.site.values
        _, split, _ = load(o, s)
        legal = np.setdiff1d(np.r_[split["discover"], split["cal"]], ban)
        assert set(legal) == set(z.loc[z.role == "replication", "idx"])
        assert set(split["confirm"]) == set(z.loc[z.role == "confirm", "idx"])
        frames.append(z)
    x = pd.concat(frames, ignore_index=True)
    rows, by = [], []
    measures = checks + ["support", "pay"]
    for role, a in x.groupby("role"):
        assert np.isfinite(a[measures]).all().all()
        eff, site = estimate(a, measures)
        if role == "replication":
            assert not set(a.idx) & set(ban)
            assert a.idx.nunique() == 226
            tested = eff[eff.metric.isin(checks)].copy()
            tested["holm"] = holm(tested.p)
            tested["states"] = len(a)
            write(tested, "rank_replication")
            print(
                tested[
                    ["metric", "estimate", "low", "high", "positive", "holm"]
                ].to_string(index=False)
            )
        else:
            assert set(a.idx) == set(ban)
            cols = [k for k in a if "__" in k]
            patients = collapse(a, cols + ["positive"])
            assert patients.positive.isin([0, 1]).all()
            prevalence = patients.positive.mean()
            strat = patients.groupby([patients.index.get_level_values(0), "positive"])[
                cols
            ].mean()
            assert len(strat) == 10
            steady = (
                strat.xs(0, level="positive") * (1 - prevalence)
                + strat.xs(1, level="positive") * prevalence
            )
            original = patients.groupby(level=0)[cols].mean()
            for kind, m in [("observed", original), ("common_mix", steady)]:
                for service in ["first_oct", "second_oct", "second_colpo"]:
                    for weight in [1, 2]:
                        d = {
                            k: m[service + "__" + str(weight) + "__" + k].mean()
                            for k in ["direction", "curvature", "gross"]
                        }
                        assert np.isclose(d["direction"] - d["curvature"], d["gross"])
                        rows.append(
                            dict(
                                mix=kind,
                                service=service,
                                weight=weight,
                                **d,
                                net=d["gross"] - cfg["cost"],
                                pooled_fraction=prevalence,
                            )
                        )
        site["role"] = role
        by.append(site)
    write(rows, "reader_terms")
    write(pd.concat(by), "rank_centers")


if __name__ == "__main__":
    ban = excluded()
    assert len(ban) == 708
    cache.mkdir(exist_ok=True)
    mode = sys.argv[1]
    if mode == "summary":
        summarize(ban)
    else:
        assert mode in ["0", "1", "smoke"] and torch.cuda.device_count() == 1
        raw = scan()
        for i, (o, s) in enumerate(jobs):
            if str(i % 2) == mode or (i == 0 and mode == "smoke"):
                process(o, s, raw, ban)
