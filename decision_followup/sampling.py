"""Exhaustive finite-population deletion control and fixed-pair algebra check."""

import itertools
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from decision_v6.model import center, forward, scaled
from decision_v8.probe import summary, shift, features, menu, cuts
from .rules import recenter

TRIPLES = list(itertools.combinations(range(10), 3))


def all_scores(t, pack, z):
    x = scaled(t.x, pack["st"])
    blank = np.c_[x, np.zeros_like(t.f)]
    blind = forward(pack["M1"], blank)
    zero = forward(pack["M6"], blank)
    mu = pack["mu"].predict(x)
    result = []
    for triple in TRIPLES:
        f = np.c_[t.f[:, :-64], summary(np.delete(z, triple, axis=1))]
        diff = forward(pack["M6"], np.c_[x, scaled(f, pack["sf"]) - mu]) - zero
        result.append(menu(np.where(t.L, blind + center(diff, t.L), np.nan)))
    return np.stack(result)


def centers(windows, base, a, b, gap):
    paid = (a != b) & (a < 2) & (b < 2)
    stop = (a != b) & ~paid
    shared = shift(windows, a, b, gap)
    indep = shift(windows, a, b, gap, True)
    np.testing.assert_allclose(shared[stop], indep[stop], atol=1e-11)
    out = {
        "shared_sd": shared[:, 0],
        "shared_flip": shared[:, 1],
        "full_sd": indep[:, 0],
        "full_flip": indep[:, 1],
    }
    for name, alpha in [("slots", 11 / 14), ("equal", 0.5)]:
        alt = recenter(windows, base, alpha)
        h = shift(alt, a, b, gap)
        u = shift(alt, a, b, gap, True)
        np.testing.assert_allclose(shared[paid], h[paid], atol=1e-10)
        err = abs(u[:, 0] ** 2 - (alpha**2 + (1 - alpha) ** 2) * shared[:, 0] ** 2)
        assert np.all(err[paid] < 1e-12)
        out.update(
            {
                name + "_sd": u[:, 0],
                name + "_flip": u[:, 1],
                name + "_identity_error": err,
            }
        )
    return out


def errors(x, y, folds, cap):
    pred = np.full(len(y), np.nan)
    for i, j in folds:
        if not j.any():
            continue
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x[i], y[i])
        pred[j] = pipe.predict(x[j]).clip(0, cap)
    return (pred - y) ** 2


def diagnostic(t, pack, z, seed, ids, scores, old, cfg):
    C, H, a, b = features(t, pack, z, seed)
    np.testing.assert_array_equal(a, scores["F"].argmax(1))
    np.testing.assert_array_equal(b, scores["B"].argmax(1))
    sw = a != b
    np.testing.assert_array_equal(sw, old.change)
    gap = np.diff(
        np.stack([scores["F"][np.arange(len(a)), k] for k in [b, a]]), axis=0
    )[0]
    all120 = all_scores(t, pack, z)
    windows = all120[[TRIPLES.index(tuple(c)) for c in cuts(seed)["shared"]]]
    out = centers(windows, scores["B"], a, b, gap)
    np.testing.assert_allclose(shift(windows, a, b, gap), H["shared"], atol=1e-10)
    aug = {
        "base": C,
        "shared": np.c_[C, H["shared"]],
        "independent": np.c_[C, H["independent"]],
        "random": np.c_[C, H["random"]],
        "all120": np.c_[C, shift(all120, a, b, gap)],
    }
    rng = np.random.default_rng(cfg["rng"] + seed)
    for k, panel in enumerate(rng.integers(len(all120), size=(32, 8))):
        aug[f"panel{k}"] = np.c_[C, shift(all120[panel], a, b, gap)]
    folds = []
    for tr, va in KFold(5, shuffle=True, random_state=seed).split(ids):
        i = sw & np.isin(t.i, ids[tr])
        j = sw & np.isin(t.i, ids[va])
        assert not set(t.i[i]) & set(t.i[j])
        folds.append((i, j))
    for target, cap in [("error", 1), ("harm", None)]:
        y = old[target].to_numpy()
        for name, x in aug.items():
            key = target + "_" + name
            val = errors(x, y, folds, cap)
            assert np.isfinite(val[sw]).all() and np.isnan(val[~sw]).all()
            if key in old:
                np.testing.assert_allclose(val[sw], old[key].to_numpy()[sw], atol=1e-9)
            out[key] = val
    return out
