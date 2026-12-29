"""Show observed frame dependence and incremental prediction, not policy performance."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/v8")


def save(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(f"figures/v8/{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    lag = pd.read_csv(R / "lag.csv")
    f, (x, y) = plt.subplots(1, 2, figsize=(10, 3.75), layout="constrained")
    for site, t in lag.groupby("site"):
        x.plot(t.lag, t.pearson, "o-", label=site, markersize=3)
    x.legend(frameon=False, ncols=2, fontsize=8)
    x.set(
        xlabel="Frame index separation",
        ylabel="Mean feature correlation",
        title="A   Frozen OCT features",
    )
    rank = pd.read_csv(R / "rank_all.csv").mean(numeric_only=True)
    for i, name in enumerate(["winner_change", "rank_change"]):
        vals = [rank[k + "_" + name] * 100 for k in ["shared", "random", "permuted"]]
        cont = y.bar(
            np.arange(3) + 0.35 * (i - 0.5),
            vals,
            0.34,
            color=["#0b7771", "#39517f"][i],
            label=["Top choice", "Any rank"][i],
        )
        y.bar_label(cont, fmt="%.2f", fontsize=9, padding=2)
    y.set(
        xticks=range(3),
        xticklabels=["Contiguous", "Random", "Shuffled\nwindows"],
        ylabel="Change rate (%)",
        ylim=(0, 13),
        title="B   Deleting three frames",
    )
    y.legend(frameon=False, ncols=2, fontsize=9)
    save(f, "feedback")
    a = pd.read_csv(R / "by_center.csv")
    m = pd.read_csv(R / "contrasts.csv")
    f, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, t, title in zip(
        axes,
        ["error", "harm"],
        ["A   Harmful switch probability", "B   Harm magnitude"],
    ):
        z = pd.concat(
            [
                a[(a.target == t) & (a.reference == "base")],
                m[(m.target == t) & (m.reference == "base")].assign(
                    site="Equal-site mean"
                ),
            ],
            ignore_index=True,
        )
        z[["gain", "low", "high", "minimum"]] *= 1000
        for i, k in z.iterrows():
            ax.errorbar(
                k.gain,
                i,
                xerr=[[k.gain - k.low], [k.high - k.gain]],
                fmt="o",
                capsize=3,
                c="#166d67" if i != 5 else "#b85027",
            )
        ax.axvline(0, c="#888", lw=1)
        ax.axvline(
            z.minimum.iloc[-1], ls="--", color="#39517f", label="Screening threshold"
        )
        ax.set_yticks(range(6), z.site)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Error reduction vs base (×10⁻³, 95% CI)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
    save(f, "prediction")


if __name__ == "__main__":
    plot()
