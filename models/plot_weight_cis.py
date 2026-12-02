from pathlib import Path

import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MIN_COUNTS = [50, 500]
COLORS = {"positive": "#257de0", "negative": "#ec4647"}  
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def plot(min_count):
    table = pd.read_csv(REPORTS / f"naive_bayes_Reviews_weight_CIs_min{min_count}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), constrained_layout=True)
    panels = [("positive", "Most positive words"), ("negative", "Most negative words")]

    for ax, (direction, title) in zip(axes, panels):
        rows = table[table["direction"] == direction].reset_index(drop=True)
        positions = list(range(len(rows)))
        color = COLORS[direction]

        ax.hlines(positions, rows["ci_low"], rows["ci_high"], color=color, linewidth=2)
        ax.plot(rows["weight"], positions, "o", color=color, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)

        ax.set_yticks(positions)
        ax.set_yticklabels(rows["word"], color=TEXT)
        ax.invert_yaxis()  # strongest word at the top
        ax.set_title(title, color=TEXT, loc="left", fontsize=12)
        ax.set_xlabel("Weight: log P(word | positive) − log P(word | negative)", color=TEXT_SECONDARY)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, length=0)

    fig.suptitle(
        f"Naive Bayes word weights",
        color=TEXT, fontsize=13, x=0.01, ha="left",
    )
    output_path = REPORTS / f"naive_bayes_Reviews_weight_CIs_min{min_count}.png"
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    for min_count in MIN_COUNTS:
        plot(min_count)


if __name__ == "__main__":
    main()