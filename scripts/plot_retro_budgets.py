"""Plot sensitivity and specificity against acquired evidence in the paired cohort."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

METHODS = {
    "ppo_uniform": ("Uniform PPO", "#627B92"),
    "ppo_recoverable": ("Recoverable PPO", "#166658"),
    "ppo_recoverable_preference": ("RSI preference PPO", "#9B4D2D"),
}
MODES = {"oct_text": "OCT + clinical fields", "oct_colpo_text": "OCT + colposcopy + clinical fields"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--acquisition", choices=("point or view", "imaging modality"), required=True)
    args = parser.parse_args()
    with (args.results / "macro_results.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), layout="constrained")
    for col, (mode, title) in enumerate(MODES.items()):
        axes[0, col].set_title(title, fontsize=12, loc="left")
        for row_number, metric in enumerate(("sensitivity", "specificity")):
            ax = axes[row_number, col]
            for method, (_, color) in METHODS.items():
                points = sorted((r for r in rows if r["cohort"] == "historical_external"
                                 and r["mode"] == mode and r["method"] == method),
                                key=lambda row: int(row["budget"]))
                x = [float(r["mean_calls_per_patient"]) for r in points]
                y = [float(r[f"mean_center_{metric}"]) for r in points]
                ax.plot(x, y, "o-", color=color, linewidth=1.7, markersize=4)
                for point, px, py in zip(points, x, y):
                    ax.annotate(point["budget"], (px, py), xytext=(3, 4),
                                textcoords="offset points", fontsize=7, color=color)
            ax.set_ylim(0, 1.04)
            ax.set_xlim(-0.1, 6.3)
            ax.set_ylabel(metric.title())
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.2)
            if row_number:
                ax.set_xlabel("Mean acquired evidence per examination")
    legend = [Line2D([0], [0], marker="o", color=color, label=label) for label, color in METHODS.values()]
    fig.legend(handles=legend, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"Jingzhou and Shiyan holdout | Acquisition unit: {args.acquisition}\n"
                 "Marker labels show the call budget", fontsize=13, ha="left", x=0.04)
    fig.savefig(args.results / "budget_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
