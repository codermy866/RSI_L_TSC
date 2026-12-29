"""Source verification only. Compute diagnostics before looking up the loss bank."""

import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decision_v3.data import load, sites
from decision_v6.model import center, folder, forward, outcomes, scaled, scan

from .scan import R

cfg8 = json.loads(Path("configs/v8/protocol.json").read_text())
modes = ["shared", "random", "independent", "permuted"]


def menu(q):
    return np.c_[
        np.nanmean(q[:, 5:], 1) - cfg8["cost"],
        q[:, 2:5].mean(1) - cfg8["cost"],
        np.zeros(len(q)),
    ]


def cuts(seed):
    rng = np.random.default_rng(seed)
    windows = np.arange(8)[:, None] + np.arange(3)
    rand = np.stack([rng.choice(10, 3, False) for _ in windows])
    return {"shared": windows, "random": rand, "permuted": rng.permutation(10)[windows]}


def summary(z):
    return np.c_[z.mean(1), z.std(1)]


def shift(v, a, b, gap, ind=False):
    r = np.arange(len(a))
    x = v[:, r, a]
    y = v[:, r, b]
    d = (x[:, None] - y[None, :]).reshape(-1, len(a)) if ind else x - y
    return np.c_[d.std(0), (d < 0).mean(0), abs(d - gap).mean(0)]


def features(t, pack, z, seed, extra=None):
    x = scaled(t.x, pack["st"])
    blank = np.c_[x, np.zeros_like(t.f)]
    blind = forward(pack["M1"], blank)
    zero = forward(pack["M6"], blank)
    mu = pack["mu"].predict(x)

    def calc(f):
        signal = forward(pack["M6"], np.c_[x, scaled(f, pack["sf"]) - mu]) - zero
        return menu(np.where(t.L, blind + center(signal, t.L), np.nan))

    assert np.allclose(summary(z), t.f[:, -64:], atol=2e-6)
    base = menu(np.where(t.L, blind, np.nan))
    post = calc(t.f)
    a = post.argmax(1)
    b = base.argmax(1)
    r = np.arange(len(a))
    gap = post[r, a] - post[r, b]
    margin = np.diff(np.sort(post)[:, 1:], axis=1)
    C = np.c_[
        t.x[:, :22],
        t.p,
        abs(t.p - 0.5),
        np.eye(12)[t.k - 8],
        np.eye(3)[a],
        np.eye(3)[b],
        base,
        post,
        gap,
        margin,
    ]
    H = {}
    for name, blocks in cuts(seed).items():
        v = []
        for block in blocks:
            sub = np.delete(z, block, axis=1)
            v.append(calc(np.c_[t.f[:, :-64], summary(sub)]))
        scores = np.stack(v)
        if extra is not None:
            extra[name + "_winner_change"] = (scores.argmax(2) != a[None, :]).mean(0)
            extra[name + "_rank_change"] = (
                (np.argsort(scores, axis=2) != np.argsort(post, axis=1)[None, :, :])
                .any(2)
                .mean(0)
            )
        H[name] = shift(scores, a, b, gap)
        if name == "shared":
            H["independent"] = shift(scores, a, b, gap, True)
    if extra is not None:
        perm = np.random.default_rng(seed).permutation(10)
        shuffled = calc(np.c_[t.f[:, :-64], summary(z[:, perm])])
        extra["permutation_score_max"] = abs(post - shuffled).max(1)
        extra["permutation_winner_change"] = shuffled.argmax(1) != a
    return C, H, a, b


def probe(site, seed, frames):
    dest = R / "private" / f"{site}_{seed}.parquet"
    if dest.exists():
        return
    c, s, _ = load(site, seed)
    path = folder(site, seed)
    with np.load(path / "A1.npz") as f:
        h = np.isin(f["i"], s["verify"])
        t = NS(**{k: f[k][h] for k in ("i", "k", "x", "p", "m", "f", "L")})
    assert set(t.i) == set(s["verify"]) and not set(t.i) & (
        set(s["train"]) | set(s["test"])
    )
    assert (t.m.sum(1) == 1).all() and t.m[np.arange(len(t.i)), t.k].all()
    pack = torch.load(path / "A1.pt", weights_only=False)
    z = frames[t.i, t.k - 8]
    C, H, a, b = features(t, pack, z, seed)
    with np.load(path / "A1.npz") as f:
        assert np.array_equal(f["y"][h], c.labels[t.i])
        t.y = f["y"][h]
        t.after = f["after"][h]
    q = menu(outcomes(t))
    r = np.arange(len(a))
    d = q[r, a] - q[r, b]
    sw = a != b
    df = pd.DataFrame(
        {
            "idx": t.i,
            "site": c.centers[t.i],
            "seed": seed,
            "outer": site,
            "change": sw,
            "delta": d,
            "error": (d < 0).astype(float),
            "harm": (-d).clip(0),
        }
    )
    for name, v in H.items():
        for j, stat in enumerate(["sd", "flip", "abs"]):
            df[name + "_" + stat] = v[:, j]
    for target in ["error", "harm"]:
        y = df[target].to_numpy()
        for name, x in [("base", C)] + [(k, np.c_[C, H[k]]) for k in modes]:
            pred = np.full(len(y), np.nan)
            for tr, va in KFold(5, shuffle=True, random_state=seed).split(s["verify"]):
                i = sw & np.isin(t.i, s["verify"][tr])
                j = sw & np.isin(t.i, s["verify"][va])
                assert not set(t.i[i]) & set(t.i[j])
                if not j.any():
                    continue
                model = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x[i], y[i])
                pred[j] = model.predict(x[j]).clip(0, 1 if target == "error" else None)
            assert np.isfinite(pred[sw]).all()
            df[target + "_" + name] = (pred - y) ** 2
    tmp = dest.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(dest)
    print(site, seed, len(df), sw.sum(), flush=True)


if __name__ == "__main__":
    frames = scan()[:, :, :, :32]
    frames /= np.linalg.norm(frames, axis=3, keepdims=True).clip(1e-6)
    for i, (site, seed) in enumerate(itertools.product(sites, cfg8["seeds"])):
        if i % 2 == int(sys.argv[1]):
            probe(site, seed, frames)
