"""Statistics over patients, including a single 13-contrast family."""

import json

import numpy as np
import pandas as pd

from decision_v7.study import holm

from .replay import P, R, cfg, jobs, sha, signature, sites


def load_frames():
    vv, cc, log = [], [], []
    for o, s in jobs:
        path = P / f"{o}_{s}"
        rec = json.loads((path / "DONE").read_text())
        assert rec.pop("signature") == signature(o, s)
        for name, h in rec.pop("hashes").items():
            assert sha(path / name) == h
        for role, out in [("verify", vv), ("confirm", cc)]:
            df = pd.read_parquet(path / (role + ".parquet"))
            assert df.outer.eq(o).all() and df.seed.eq(s).all()
            assert rec[role] == len(df) and set(df.site) == set(sites) - {o}
            assert df.groupby("idx").size().eq(12).all()
            out.append(df)
        assert not set(vv[-1].idx) & set(cc[-1].idx)
        log.append(rec)
    v, c = [pd.concat(x, ignore_index=True) for x in [vv, cc]]
    assert len(v) == 15156 and (v.a != v.b).sum() == 6054 and v.idx.nunique() == 698
    assert (
        pd.concat([v[["idx", "site"]], c[["idx", "site"]]])
        .groupby("idx")
        .site.nunique()
        .max()
        == 1
    )
    return v, c, pd.DataFrame(log)


def write(df, k):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    assert (
        not df.empty
        and np.isfinite(df.select_dtypes("number")).all().all()
        and not df.isna().any().any()
    ), k
    df.to_csv(R / (k + ".csv"), index=False, float_format="%.13g")


def collapse(x, cols):
    return x.groupby(["site", "idx", "seed"])[cols].mean().groupby(level=[0, 1]).mean()


def estimate(x, cols):
    d = collapse(x, cols)
    assert np.isfinite(d).all().all() and set(d.index.levels[0]) == set(sites)
    rng = np.random.default_rng(cfg["rng"])
    draws = []
    rows = []
    for site in sites:
        mat = d.loc[site].to_numpy()
        n = len(mat)
        w = rng.multinomial(n, np.full(n, 1 / n), size=cfg["bootstrap"]) / n
        est = mat.mean(0)
        sims = w @ mat
        lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
        draws.append(np.vstack([est, sims]))
        for j, k in enumerate(cols):
            rows.append(
                {
                    "site": site,
                    "n": n,
                    "metric": k,
                    "estimate": est[j],
                    "low": lo[j],
                    "high": hi[j],
                }
            )
    a = np.stack(draws)
    avg = a.mean(0)
    out = []
    for j, k in enumerate(cols):
        centers = a[:, 0, j]
        point = avg[0, j]
        vals = avg[1:, j]
        p = (1 + np.count_nonzero(abs(vals - point) >= abs(point))) / (1 + len(vals))
        lo, hi = np.quantile(vals, [0.025, 0.975])
        without = (centers.sum() - centers) / 4
        out.append(
            {
                "metric": k,
                "n": len(d),
                "estimate": point,
                "low": lo,
                "high": hi,
                "p": p,
                "positive": int((centers > 0).sum()),
                "min_site_name": sites[centers.argmin()],
                "max_site_name": sites[centers.argmax()],
                "max_site": centers.max(),
                "min_site": centers.min(),
                "sd": centers.std(ddof=1),
                "min_without_one": without.min(),
                "max_without_one": without.max(),
                "pooled": d[k].mean(),
            }
        )
    return pd.DataFrame(out), pd.DataFrame(rows)


def transitions(df, role):
    a, b = df.a, df.b
    d = df.delta if role == "verify" else df["F__utility"] - df["B__utility"]
    flags = {
        "paid_paid": (a != b) & (a < 2) & (b < 2),
        "to_stop": (a == 2) & (b < 2),
        "from_stop": (a < 2) & (b == 2),
        "stay": (a == b),
    }
    rows = []
    for k, f in flags.items():
        z = df[["site", "idx", "seed"]].copy()
        z["freq"] = f.astype(float)
        z["benefit"] = (d * f).clip(lower=0)
        z["harm"] = (-d * f).clip(lower=0)
        z["contribution"] = d * f
        z["loss_event"] = ((d < 0) & f).astype(float)
        cols = list(z.columns[3:])
        all_pat = collapse(z, cols)
        group = all_pat.groupby(level=0).mean()
        stats = group.mean()
        for name, sel, r in [("macro", f, stats)] + [
            (s, (df.site == s) & f, group.loc[s]) for s in sites
        ]:
            rows.append(
                dict(
                    role=role,
                    site=name,
                    transition=k,
                    states=int(sel.sum()),
                    patients=df.loc[sel, "idx"].nunique(),
                    **r.to_dict(),
                    weighted_harm_rate=r.loss_event / max(r.freq, 1e-15),
                )
            )
    return rows


def run():
    v, c, status = load_frames()
    write(status, "folds")
    write(transitions(v, "verify") + transitions(c, "confirm"), "transitions")
    cover = []
    for s in sites:
        a = set(v[v.site == s].idx)
        b = set(c[c.site == s].idx)
        cover.append(
            {
                "site": s,
                "verify": len(a),
                "confirm": len(b),
                "across_folds_both": len(a & b),
                "union": len(a | b),
            }
        )
    write(cover, "coverage")
    prespecified = (
        cfg["primary_confirm_differences"] + cfg["primary_verify_differences"]
    )
    for k in cfg["primary_confirm_differences"]:
        if "-" in k:
            a, b = k.split("-")
            c[k] = c[a + "__utility"] - c[b + "__utility"]
    policy = [k.split("__")[0] for k in c if k.endswith("__utility")]
    all_cols = [
        k
        for k in c
        if k not in ["site", "seed", "outer", "idx", "a", "b", "ac"]
        and ("__" not in k or k.endswith("__utility"))
    ]
    ce, by = estimate(c, all_cols)
    rows = []
    for name in policy:
        keys = [k for k in c if k.startswith(name + "__")]
        means = collapse(c, keys).groupby(level=0).mean()
        for site, r in [("macro", means.mean())] + list(means.iterrows()):
            vals = {k.split("__")[1]: z for k, z in r.items()}
            if site == "macro":
                e = ce[ce.metric == name + "__utility"].iloc[0]
            else:
                e = by[(by.site == site) & (by.metric == name + "__utility")].iloc[0]
            assert abs(e.estimate - vals["utility"]) < 1e-12
            rows.append(dict(policy=name, site=site, **vals, low=e.low, high=e.high))
    write(rows, "policies")
    write(ce.drop(columns="p"), "confirm_effects")
    write(by, "confirm_centers")
    paid = (v.a != v.b) & (v.a < 2) & (v.b < 2)
    assert paid.sum() == 2113
    p = v[paid]
    assert max(p.equal_identity_error.max(), p.slots_identity_error.max()) < 1e-12
    metrics = [
        k + "_" + stat
        for k in ["shared", "full", "slots", "equal"]
        for stat in ["sd", "flip"]
    ]
    gauge = collapse(p, metrics).groupby(level=0).mean()
    gauge.loc["macro"] = gauge.mean()
    write(gauge.reset_index(), "centering")
    primary = [ce[ce.metric.isin(prespecified)]]
    byseed = []

    def seed_rows(x, cols, role):
        for s in cfg["seeds"]:
            sub = x[x.seed == s]
            d = collapse(sub, cols)
            for k, val in d.groupby(level=0).mean().mean().items():
                byseed.append(
                    {
                        "role": role,
                        "seed": s,
                        "metric": k,
                        "estimate": val,
                        "n": len(d),
                        "sites": len(set(d.index.get_level_values(0))),
                    }
                )

    seed_rows(c, cfg["primary_confirm_differences"], "confirm")
    verify, centers, panels = [], [], []
    for flag, subset in [
        ("all", v.a != v.b),
        ("paid", paid),
        ("stop", (v.a != v.b) & ~paid),
    ]:
        a = v[subset].copy()
        keys = []
        for target in ["error", "harm"]:
            shared = a[target + "_shared"]
            for ref in ["base", "independent", "random", "all120", "shared"]:
                name = (
                    target
                    + "_"
                    + ref
                    + "_minus_shared"
                    + ("" if flag == "all" else "_" + flag)
                )
                if ref == "shared":
                    name = target + "_shared_mse_" + flag
                a[name] = a[target + "_" + ref] - (shared if ref != "shared" else 0)
                keys.append(name)
            vals = (
                collapse(
                    a,
                    [target + "_panel" + str(i) for i in range(32)]
                    + [target + "_shared"],
                )
                .groupby(level=0)
                .mean()
                .mean()
            )
            diff = vals.values[:-1] - vals.values[-1]
            for i, r in enumerate(diff):
                panels.append(
                    {
                        "group": flag,
                        "target": target,
                        "panel": i,
                        "random_minus_shared": r,
                    }
                )
        es, z = estimate(a, keys)
        verify.append(es)
        centers.append(z)
        primary.append(es[es.metric.isin(prespecified)])
        seed_rows(a, keys, "verify_" + flag)
    write(pd.concat(verify).drop(columns="p"), "verify_effects")
    write(pd.concat(centers), "verify_centers")
    write(panels, "panels")
    write(byseed, "seeds")
    combined = pd.concat(primary).set_index("metric").loc[prespecified].reset_index()
    assert len(combined) == len(set(combined.metric)) == 13
    combined["holm"] = holm(combined.p)
    write(combined, "primary")
    gate = combined[combined.metric.str.startswith("Fc-")]
    assert len(gate) == 5
    support = bool(
        ((gate.estimate >= 0.0025) & (gate.holm < 0.05) & (gate.positive >= 4)).all()
    )
    decision = {
        "source_only": True,
        "prior_v8": "INCONCLUSIVE",
        "new_intercept_supported": support,
        "folds": len(status),
        "verify_states": len(v),
        "confirm_states": len(c),
        "verify_patients": v.idx.nunique(),
        "confirm_patients": c.idx.nunique(),
        "patient_intersection": len(set(v.idx) & set(c.idx)),
        "variance_error_max": float(
            max(p.equal_identity_error.max(), p.slots_identity_error.max())
        ),
    }
    (R / "audit.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision))
    print(
        combined[["metric", "estimate", "low", "high", "positive", "holm"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    run()
