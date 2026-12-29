"""Fold-local verification and confirmation. Score actions only after they are fixed."""

import hashlib, itertools, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from decision_v6.model import (
    reader,
    states,
    replay,
    scan,
    folder,
    predict6,
    outcomes,
    sites,
    probability_loss,
    empty,
)
from decision_v8.probe import menu, cfg8
from .rules import calibration, plan, evaluate
from .sampling import diagnostic

cfg = json.loads(Path("configs/v8_followup/protocol.json").read_text())
R = Path("results/v8_followup")
P = R / "private"
history = Path(os.environ["R8"]) / "private"
jobs = list(itertools.product(sites, cfg["seeds"]))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(o, s):
    files = [
        Path("configs/v8_followup/protocol.json"),
        history / "source.sha256",
        history / f"{o}_{s}.parquet",
        folder(o, s) / "A1.pt",
        Path(os.environ["WORK"]) / "readers" / f"{o}_{s}" / "R1_1.joblib",
        Path(os.environ["ROOT"])
        / "solver"
        / f"center{sites.index(o)}_seed{s}"
        / "DONE",
        *[
            Path("decision_followup") / (f + ".py")
            for f in ["rules", "sampling", "replay"]
        ],
    ]
    return hashlib.sha256("".join(map(sha, files)).encode()).hexdigest()


def read_scores(e, role, frames, pack):
    assert role in ("verify", "confirm")
    ids = e.s[role]
    assert np.all(e.groups[ids] == 3)
    t = states(e, ids, "A1", frames)
    assert (t.m.sum(1) == 1).all() and t.m[np.arange(len(t.i)), t.k].all()
    assert (t.L[:, 5:].sum(1) == 11).all() and t.L[:, 2:5].all()
    assert np.all(e.c.labels == -1) and np.all(t.x[:, 43:] == 0)
    assert np.all(t.x[:, 2:22] == e.c.available[t.i])
    assert np.all(t.x[:, 22:42] == t.m)
    z = frames[t.i, t.k - 8, :, :32]
    z = z / np.linalg.norm(z, axis=2, keepdims=True).clip(1e-6)
    assert abs(t.f[:, 1:33] - z[:, 4]).max() < 2e-5
    v = predict6(pack, t)
    scores = {
        alias: menu(np.where(t.L, v[k], np.nan))
        for alias, k in [("B", "M1"), ("F", "M6"), ("absolute", "Absolute")]
    }
    assert all(np.isfinite(x).all() for x in scores.values())
    return t, scores, z


def bank(e, t, y):
    t.after = replay(e, t)
    t.y = y[t.i]
    q = menu(outcomes(t))
    assert np.isfinite(q).all() and (q[:, 2] == 0).all()
    return q


def fields(e, t, o, s):
    assert o not in e.c.centers[t.i]
    return dict(idx=t.i, site=e.c.centers[t.i], outer=o, seed=s)


def fold(o, s, frames):
    start = time.monotonic()
    path = P / f"{o}_{s}"
    path.mkdir(exist_ok=True)
    stamp = path / "DONE"
    sig = signature(o, s)
    if stamp.exists():
        record = json.loads(stamp.read_text())
        assert record["signature"] == sig
        assert all(sha(path / k) == h for k, h in record["hashes"].items())
        print("verified", o, s, flush=True)
        return
    e, y = reader(o, s)
    assert set(e.s["verify"]).isdisjoint(e.s["confirm"])
    assert not set(e.s["test"]) & set(np.r_[e.s["verify"], e.s["confirm"]])
    assert (e.c.labels == -1).all() and cfg8["cost"] == cfg["cost"] == 0.025
    pack = torch.load(folder(o, s) / "A1.pt", weights_only=False, map_location="cuda:0")
    t, v, z = read_scores(e, "verify", frames, pack)
    old = pd.read_parquet(history / f"{o}_{s}.parquet")
    np.testing.assert_array_equal(t.i, old.idx)
    assert old.outer.eq(o).all() and old.seed.eq(s).all()
    diagnostics = diagnostic(t, pack, z, s, e.s["verify"], v, old, cfg)
    q = bank(e, t, y)
    a = v["F"].argmax(1)
    b = v["B"].argmax(1)
    r = np.arange(len(q))
    np.testing.assert_allclose(q[r, a] - q[r, b], old.delta, atol=1e-10)
    fit = calibration(v, q, e.c.centers[t.i])
    vdf = pd.DataFrame(
        {**fields(e, t, o, s), "a": a, "b": b, "delta": old.delta, **diagnostics}
    )
    t, v, _ = read_scores(e, "confirm", frames, pack)
    actions, refs = plan(v, fit, cfg["cost"])
    # The policy sees no labels or unqueried outcomes. Only retrospective scoring below.
    q = bank(e, t, y)
    data = evaluate(q, actions, t.i, cfg["cost"])
    p0 = e.predict(t.i, empty(t.i))
    l0 = probability_loss(t.y, p0, 2)
    l1 = probability_loss(t.y, t.p, 2)
    data.update(
        initial_loss=l0,
        first_loss=l1,
        first_oct_gross=l0 - l1,
        first_oct_net=l0 - l1 - cfg["cost"],
        second_oct_gross=q[:, 0] + cfg["cost"],
        second_colpo_gross=q[:, 1] + cfg["cost"],
    )
    for k, x in refs.items():
        win = x[:, :2].argmax(1)
        r = np.arange(len(q))
        data["fee_bias_" + k] = x[r, win] - q[r, win]
    cdf = pd.DataFrame(
        {
            **fields(e, t, o, s),
            "a": actions["F"],
            "b": actions["B"],
            "ac": actions["Fc"],
            **data,
        }
    )
    assert np.isfinite(cdf.select_dtypes("number")).all().all()
    hashes = {}
    for role, df in [("verify", vdf), ("confirm", cdf)]:
        assert set(df.idx) == set(e.s[role]) and df.groupby("idx").size().eq(12).all()
        f = path / (role + ".parquet")
        tmp = f.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(f)
        hashes[f.name] = sha(f)
    rec = dict(
        outer=o,
        seed=s,
        verify=len(vdf),
        confirm=len(cdf),
        **fit,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=round(time.monotonic() - start, 3),
        hashes=hashes,
        signature=sig,
    )
    stamp.with_suffix(".tmp").write_text(json.dumps(rec))
    stamp.with_suffix(".tmp").replace(stamp)
    print(o, s, len(vdf), len(cdf), rec["seconds"], "s", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ["smoke", "0", "1"]
    assert torch.cuda.device_count() == 1
    raw = scan()
    assert raw.shape == (935, 12, 10, 65)
    for j, (o, s) in enumerate(jobs):
        if (mode == "smoke" and j == 0) or mode == str(j % 2):
            fold(o, s, raw)
