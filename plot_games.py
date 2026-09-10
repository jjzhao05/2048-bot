import argparse
import csv
import math

import matplotlib.pyplot as plt
import numpy as np


def load(path):
    scores = []
    max_tiles = []
    steps = []
    seconds = []

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            scores.append(int(row["score"]))
            max_tiles.append(int(row["max_tile"]))
            steps.append(int(row["steps"]))
            seconds.append(float(row["seconds"]))

    return scores, max_tiles, steps, seconds


DEFAULT_PATHS = {
    "Random": "outputs/random_games.csv",
    "Heuristic": "outputs/heuristic_games.csv",
    "DQN": "outputs/dqn_games.csv",
}


COLORS = {
    "DQN": "#2ca02c",
    "Heuristic": "#ff7f0e",
    "Random": "#1f77b4",
}


def distribution(ax, values_by_agent, title, xlabel):
    values = [value for series in values_by_agent.values() for value in series]
    bins = np.geomspace(min(values), max(values), 28)

    for name, series in values_by_agent.items():
        ax.hist(
            series,
            bins=bins,
            weights=np.full(len(series), 100 / len(series)),
            histtype="step",
            linewidth=2.2,
            label=name,
            color=COLORS.get(name),
        )

    ax.set_xscale("log")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("games (%)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)


def max_tile_distribution(ax, max_tiles):
    exponents = {
        name: [int(math.log2(tile)) for tile in tiles]
        for name, tiles in max_tiles.items()
    }
    all_exponents = [exponent for values in exponents.values() for exponent in values]
    levels = list(range(min(all_exponents), max(all_exponents) + 1))
    names = list(exponents)
    width = 0.24

    for index, name in enumerate(names):
        percentages = [100 * exponents[name].count(level) / len(exponents[name]) for level in levels]
        offset = (index - (len(names) - 1) / 2) * width
        ax.bar(
            np.array(levels) + offset,
            percentages,
            width=width,
            label=name,
            color=COLORS.get(name),
            alpha=0.85,
        )

    ax.set_title("Max tile distribution", fontweight="bold")
    ax.set_xlabel("max tile")
    ax.set_ylabel("games (%)")
    ax.set_xticks(levels)
    ax.set_xticklabels([2 ** level for level in levels])
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)


def plot(paths, out):
    games = {name: load(path) for name, path in paths.items()}
    scores = {name: values[0] for name, values in games.items()}
    max_tiles = {name: values[1] for name, values in games.items()}
    steps = {name: values[2] for name, values in games.items()}

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))

    distribution(ax1, scores, title="Score distribution", xlabel="score (log scale)")
    max_tile_distribution(ax2, max_tiles)
    distribution(ax3, steps, title="Moves distribution", xlabel="moves (log scale)")

    total_games = sum(len(values) for values in scores.values())
    fig.suptitle(f"2048 bot comparison · {total_games:,} games", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_paths",
        nargs="*",
        metavar="CSV_PATH",
        help="CSV files to plot; defaults to the random, heuristic, and DQN results.",
    )
    parser.add_argument("-o", "--out", default="outputs/all_games.png")
    args = parser.parse_args()

    if args.csv_paths:
        paths = {path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].rsplit(".", 1)[0]: path
                 for path in args.csv_paths}
    else:
        paths = DEFAULT_PATHS

    plot(paths, args.out)


if __name__ == "__main__":
    main()
