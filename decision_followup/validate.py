"""Independent CPU check of GPU choices, with counterfactual masking of unqueried values."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from decision_v6.model import center, folder, reader, scaled, scan, states
from decision_v8.probe import menu

from .replay import P, jobs
from .rules import plan
from .stats import estimate, write


@torch.no_grad()
def cpu_scores(t, pack):
    x = scaled(t.x, pack["st"])
    f = scaled(t.f, pack["sf"])
    blank = np.c_[x, np.zeros_like(f)]

    def pred(k, z):
        return pack[k](torch.as_tensor(z, dtype=torch.float32)).numpy()

    b = pred("M1", blank)
    d = pred("M6", np.c_[x, f - pack["mu"].predict(x)]) - pred("M6", blank)
    return {
        k: menu(np.where(t.L, v, np.nan))
        for k, v in [
            ("B", b),
            ("F", b + center(d, t.L)),
            ("absolute", pred("Absolute", np.c_[x, f])),
        ]
    }


def cpu_check():
    raw = scan()
    log = []
    for o, s in jobs:
        path = P / f"{o}_{s}"
        fit = json.loads((path / "DONE").read_text())
        pack = torch.load(
            folder(o, s) / "A1.pt", weights_only=False, map_location="cpu"
        )
        e, _ = reader(o, s)
        ids = e.s["confirm"]
        base = states(e, ids, "A1", raw)
        scores = cpu_scores(base, pack)
        ref = pd.read_parquet(path / "confirm.parquet")
        actions, _ = plan(scores, fit, 0.025)
        dif = [
            int((actions[k] != ref[col].values).sum())
            for k, col in [("F", "a"), ("B", "b"), ("Fc", "ac")]
        ]
        assert not sum(dif)
        # For each point, change every other evidence vector, frame block and cohort label.
        # Keep the legal availability mask and the single queried response fixed.
        original = e.c.evidence[ids].copy()
        saved = raw[ids].copy()
        e.c.labels[ids] = 0
        for j in range(12):
            e.c.evidence[ids] = 99
            e.c.evidence[ids, j + 8] = original[:, j + 8]
            raw[ids] = 11
            raw[ids, j] = saved[:, j]
            e.cache.clear()
            corrupted = states(e, ids, "A1", raw)
            ix = slice(j, None, 12)
            for key in ["p", "x", "f", "L", "m"]:
                np.testing.assert_allclose(
                    getattr(corrupted, key)[ix],
                    getattr(base, key)[ix],
                    rtol=0,
                    atol=1e-12,
                )
            after = cpu_scores(corrupted, pack)
            for k in scores:
                np.testing.assert_allclose(
                    after[k][ix], scores[k][ix], rtol=0, atol=1e-10
                )
        raw[ids] = saved
        log.append(
            {
                "outer": o,
                "seed": s,
                "masked_states": len(ref),
                "action_mismatches": sum(dif),
            }
        )
    write(log, "visibility")


def decomposition():
    z = pd.concat(
        [
            pd.read_parquet(
                P / "rank" / f"{o}_{s}.parquet",
                columns=[
                    "role",
                    "idx",
                    "site",
                    "seed",
                    "vs_colpo",
                    "vs_matched",
                    "support",
                    "pay",
                ],
            )
            for o, s in jobs
        ]
    )
    rows = []
    for role, d in z.groupby("role"):
        df = d.copy()
        df["allocation"] = df["vs_colpo"] - df["vs_matched"]
        a, _ = estimate(df, ["allocation", "vs_matched", "vs_colpo", "support", "pay"])
        a["role"] = role
        rows.append(a.drop(columns="p"))
    write(pd.concat(rows), "allocation")
    old = pd.read_csv(Path(os.environ["R8"]) / "contrasts.csv")
    new = pd.read_csv("results/v8_followup/verify_effects.csv").set_index("metric")
    for r in old.itertuples():
        if r.reference != "permuted":
            assert (
                abs(
                    new.loc[r.target + "_" + r.reference + "_minus_shared", "estimate"]
                    - r.gain
                )
                < 1e-10
            )
    print("Verified frozen V8 effects and paired allocation identity.")


if __name__ == "__main__":
    cpu_check()
    decomposition()
