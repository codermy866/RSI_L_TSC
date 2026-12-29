import itertools

import numpy as np
import pandas as pd

from decision_v7.study import holm

from .probe import R, cfg8, load, scan, sites


def write(df, name):
    df.to_csv(R / (name + ".csv"), index=False)


def spatial(c):
    z = scan()[:, :, :, :32].astype(float)
    z /= np.linalg.norm(z, axis=-1, keepdims=True).clip(1e-9)
    h = z - z.mean(-1, keepdims=True)
    h /= np.linalg.norm(h, axis=-1, keepdims=True).clip(1e-9)
    data = []
    for lag in range(1, 10):
        cor = (h[:, :, :-lag] * h[:, :, lag:]).sum(-1).mean((1, 2))
        dist = np.linalg.norm(z[:, :, :-lag] - z[:, :, lag:], axis=-1).mean((1, 2))
        for site in sites:
            i = c.centers == site
            data.append(
                {
                    "site": site,
                    "lag": lag,
                    "pearson": cor[i].mean(),
                    "distance": dist[i].mean(),
                }
            )
    write(pd.DataFrame(data), "lag")


def classify(results, smallest_site):
    """Apply the frozen screening rule without target-site outcomes."""
    p = results[results.reference == "base"]
    decision = "INCONCLUSIVE"
    if smallest_site >= 30:
        if (
            (p.holm < cfg8["alpha"]) & (p.gain >= p.minimum) & (p.positive >= 4)
        ).all() and results[results.reference.isin(["random", "independent"])].gain.gt(
            0
        ).all():
            decision = "GO"
        elif (p.upper < p.minimum).any():
            decision = "NO-GO"
    return decision


def run():
    c, _, _ = load(sites[0], 17)
    spatial(c)
    pieces = []
    for o, s in itertools.product(sites, cfg8["seeds"]):
        df = pd.read_parquet(R / "private" / f"{o}_{s}.parquet")
        assert df.outer.eq(o).all() and df.seed.eq(s).all() and not df.site.eq(o).any()
        assert df.groupby("idx").size().eq(12).all() and np.array_equal(
            c.centers[df.idx], df.site
        )
        pieces.append(df)
    x = pd.concat(pieces, ignore_index=True)

    def collapse(df):
        return (
            df.groupby(["site", "idx", "seed"])
            .mean(numeric_only=True)
            .groupby(level=[0, 1])
            .mean()
        )

    y = collapse(x)
    d = collapse(x[x.change])
    assert np.isfinite(d.values).all()
    overview = y.groupby(level=0).agg(
        n=("change", "size"),
        switch=("change", "mean"),
        utility_delta=("delta", "mean"),
        loss=("harm", "mean"),
    )
    overview["switching_patients"] = d.groupby(level=0).size()
    write(overview.reset_index(), "coverage")
    write(d.groupby(level=0).mean().reset_index(), "diagnostics")
    # Descriptive unadjusted trends across patient-level average instability.
    trend = []
    for site in sites:
        z = d.loc[site]
        for proxy in [
            "shared_sd",
            "shared_flip",
            "random_sd",
            "independent_sd",
            "permuted_sd",
        ]:
            for outcome in ["error", "harm"]:
                trend.append(
                    {
                        "site": site,
                        "proxy": proxy,
                        "outcome": outcome,
                        "spearman": z[proxy].corr(z[outcome], method="spearman"),
                    }
                )
    write(pd.DataFrame(trend), "trends")
    rng = np.random.default_rng(810)
    samples = {
        s: np.vstack(
            [
                np.ones(len(d.loc[s])),
                rng.multinomial(
                    len(d.loc[s]),
                    np.ones(len(d.loc[s])) / len(d.loc[s]),
                    cfg8["bootstrap"],
                ),
            ]
        )
        / len(d.loc[s])
        for s in sites
    }
    rows = []
    center_rows = []
    for target in ["error", "harm"]:
        minimum = cfg8["minimum_brier" if target == "error" else "minimum_loss_mse"]
        for ref in ["base", "random", "independent", "permuted"]:
            diff = d[target + "_" + ref] - d[target + "_shared"]
            per = np.stack([samples[s] @ diff.loc[s].values for s in sites])
            for s, a in zip(sites, per):
                l, h = np.quantile(a[1:], [0.025, 0.975])
                center_rows.append(
                    {
                        "site": s,
                        "target": target,
                        "reference": ref,
                        "gain": a[0],
                        "low": l,
                        "high": h,
                    }
                )
            a = per.mean(0)
            l, h, u = np.quantile(a[1:], [0.025, 0.975, 1 - cfg8["alpha"] / 8])
            rows.append(
                {
                    "target": target,
                    "reference": ref,
                    "gain": a[0],
                    "low": l,
                    "high": h,
                    "upper": u,
                    "minimum": minimum,
                    "positive": (per[:, 0] > 0).sum(),
                    "worst": sites[per[:, 0].argmin()],
                    "worst_gain": per[:, 0].min(),
                    "p": (1 + np.sum(a[1:] - a[0] >= a[0])) / (cfg8["bootstrap"] + 1),
                }
            )
    by_seed = []
    for (seed, site), part in x[x.change].groupby(["seed", "site"]):
        patients = part.groupby("idx").mean(numeric_only=True)
        by_seed.append(
            {
                "seed": seed,
                "site": site,
                "n": len(patients),
                "error_reduction": (patients.error_base - patients.error_shared).mean(),
                "harm_reduction": (patients.harm_base - patients.harm_shared).mean(),
            }
        )
    write(pd.DataFrame(by_seed), "by_seed")
    results = pd.DataFrame(rows)
    results["holm"] = holm(results.p)
    write(results, "contrasts")
    write(pd.DataFrame(center_rows), "by_center")
    decision = classify(results, overview.switching_patients.min())
    (R / "decision").write_text(decision + "\n")
    print(overview)
    print(results.to_string(index=False))
    print(decision)


if __name__ == "__main__":
    run()
