import argparse
import csv
import math

import matplotlib.pyplot as plt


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


def plot(path, out):
    scores, max_tiles, steps, seconds = load(path)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    ax1, ax2, ax3, ax4 = axes.flat

    ax1.hist(scores, bins=40)
    ax1.set_title("Score distribution")
    ax1.set_xlabel("score")
    ax1.set_ylabel("games")

    exponents = [int(math.log2(t)) for t in max_tiles]
    lo, hi = min(exponents), max(exponents)

    ax2.hist(exponents, bins=range(lo, hi + 2), align="left")
    ax2.set_title("Max tile distribution")
    ax2.set_xlabel("max tile")
    ax2.set_ylabel("games")
    ax2.set_xticks(range(lo, hi + 1))
    ax2.set_xticklabels([2 ** e for e in range(lo, hi + 1)])

    ax3.hist(steps, bins=40)
    ax3.set_title("Moves distribution")
    ax3.set_xlabel("moves")
    ax3.set_ylabel("games")

    ax4.hist(seconds, bins=40)
    ax4.set_title("Time distribution")
    ax4.set_xlabel("seconds")
    ax4.set_ylabel("games")

    fig.suptitle(f"{path} ({len(scores)} games)")
    fig.tight_layout()
    fig.savefig(out)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="outputs/random_games.csv")
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args()

    out = args.out or args.csv_path.rsplit(".", 1)[0] + ".png"
    plot(args.csv_path, out)


if __name__ == "__main__":
    main()
