"""Only aggregate inputs are used in the figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results/v8_followup")
D = Path("figures/v8_followup")
labels = ["Enshi", "Jingzhou", "Shiyan", "Wuda", "Xiangyang"]
navy = "#19334c"
teal = "#007c76"
gold = "#bc512f"
slate = "#6b7f94"


def read(name):
    return pd.read_csv(R / (name + ".csv"))


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e7ea", lw=0.7)
    ax.axvline(0, color=slate, lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)


def save(fig, k):
    for ext in ["pdf", "png"]:
        fig.savefig(
            D / (k + "." + ext), bbox_inches="tight", dpi=250, facecolor="white"
        )
    plt.close(fig)


def forest(ax, df, names):
    style(ax)
    for i, row in enumerate(df.itertuples()):
        ax.plot([row.low, row.high], [i, i], color=slate, lw=2, solid_capstyle="round")
        ax.scatter(
            row.estimate,
            i,
            s=40,
            facecolor=teal if row.estimate > 0 else gold,
            edgecolor="white",
            lw=0.7,
            zorder=3,
        )
        ax.text(
            1.04,
            i,
            f"{row.holm:.3f}",
            ha="left",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=9,
        )
    ax.text(
        1.04,
        -0.78,
        "Holm p",
        ha="left",
        va="center",
        transform=ax.get_yaxis_transform(),
        fontsize=9,
        weight="bold",
    )
    ax.set_ylim(len(names) - 0.5, -1.05)
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_xlabel("Change in net utility  ·  95% marginal interval")


def plot():
    D.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "text.color": navy,
            "axes.labelcolor": navy,
            "ytick.color": navy,
            "xtick.color": navy,
            "pdf.fonttype": 42,
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13, 4.8), layout="constrained", gridspec_kw={"wspace": 0.13}
    )
    forest(
        a,
        read("primary").iloc[:9],
        [
            "Feedback – blind",
            "Continue component",
            "Ranking component",
            "Calibrated – feedback",
            "Calibrated – calibrated blind",
            "Calibrated – static",
            "Calibrated – matched",
            "Feedback – matched",
            "Calibrated – stop",
        ],
    )
    a.set_title("A   Primary source comparisons  ·  708 patients", loc="left", pad=11)
    forest(
        b,
        read("rank_replication"),
        ["vs blind ranking", "vs colposcopy", "vs OCT", "vs reassignment"],
    )
    b.set_title("B   Fixed continuation  ·  226 other patients", loc="left", pad=11)
    save(fig, "effects")
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.3, 4.8), layout="constrained", gridspec_kw={"wspace": 0.08}
    )
    data = read("confirm_centers").pivot(
        index="site", columns="metric", values="estimate"
    )
    for ax in (a, b):
        style(ax)
        ax.set_ylim(4.65, -0.7)
        ax.set_yticks(np.arange(5), labels)
    for j, (k, name, color) in enumerate(
        [
            ("first_oct_gross", "First OCT", navy),
            ("second_oct_gross", "Next OCT", teal),
            ("second_colpo_gross", "Next colposcopy", gold),
        ]
    ):
        a.barh(
            np.arange(5) + (j - 1) * 0.2, data[k], height=0.18, label=name, color=color
        )
    a.axvline(0.025, color="#9a4b73", linestyle="--", lw=1.2, label="Price")
    a.set_title("A   Gross reduction in weighted log loss", loc="left")
    a.set_xlabel("Gross gain before acquisition cost")
    a.legend(frameon=False, loc="upper right", fontsize=9)
    d = read("rank_centers")
    for j, (role, name, color) in enumerate(
        [("confirm", "Source confirm", navy), ("replication", "Post hoc check", teal)]
    ):
        sub = d[(d.role == role) & (d.metric == "vs_blind")].sort_values("site")
        b.errorbar(
            sub.estimate,
            np.arange(5) + (j - 0.5) * 0.25,
            xerr=np.array([sub.estimate - sub.low, sub.high - sub.estimate]),
            color=color,
            fmt="o",
            label=name,
            capsize=2,
            ms=5,
        )
    b.set_title("B   Ranking at identical continuation decisions", loc="left")
    b.set_xlabel("Feedback minus blind  ·  95% marginal interval")
    b.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "centers")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4), layout="constrained")
    d = read("panels")
    for ax, target, title in [
        (a, "error", "A   Harmful switch probability"),
        (b, "harm", "B   Loss magnitude"),
    ]:
        style(ax)
        for j, k in enumerate(["all", "paid", "stop"]):
            v = d[(d.group == k) & (d.target == target)].random_minus_shared.values
            ax.scatter(
                v, j + np.linspace(-0.2, 0.2, len(v)), s=14, color=slate, alpha=0.7
            )
            part = "" if k == "all" else "_" + k
            stored = read("verify_effects").set_index("metric").estimate
            for ref, color, marker in [("all120", teal, "D"), ("random", gold, "s")]:
                ax.scatter(
                    stored[target + "_" + ref + "_minus_shared" + part],
                    j,
                    s=55,
                    marker=marker,
                    edgecolor="white",
                    color=color,
                    zorder=3,
                )
        ax.set_yticks(range(3), ["All switches", "Paid pair", "STOP involved"])
        ax.set_ylim(2.5, -0.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Random minus contiguous deletion MSE")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    fig.supxlabel(
        "Grey dots   32 panels of eight draws       Orange square   Original draws       Teal diamond   All 120 triples",
        fontsize=9,
    )
    save(fig, "sampling")
