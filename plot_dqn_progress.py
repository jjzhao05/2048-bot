import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DQN_PATH = "outputs/dqn_games.csv"
DEFAULT_BASELINES = {
    "Random mean": "outputs/random_games.csv",
    "Heuristic mean": "outputs/heuristic_games.csv",
}


def load_scores(path):
    with open(path, newline="") as file:
        return [int(row["score"]) for row in csv.DictReader(file)]


def evaluation_batches(scores, games_per_evaluation):
    complete_games = len(scores) // games_per_evaluation * games_per_evaluation
    return [
        scores[index:index + games_per_evaluation]
        for index in range(0, complete_games, games_per_evaluation)
    ]


def plot(dqn_path, baseline_paths, games_per_evaluation, episodes_per_evaluation, output_path):
    dqn_scores = load_scores(dqn_path)
    if not dqn_scores:
        raise ValueError(f"No DQN games found in {dqn_path}")
    if games_per_evaluation < 1:
        raise ValueError("Games per evaluation must be at least 1")
    if episodes_per_evaluation < 1:
        raise ValueError("Episodes per evaluation must be at least 1")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    batches = evaluation_batches(dqn_scores, games_per_evaluation)
    if not batches:
        raise ValueError("No complete DQN evaluations found")
    incomplete_games = len(dqn_scores) % games_per_evaluation
    if incomplete_games:
        print(f"ignoring {incomplete_games} games from an incomplete evaluation")
    averages = [np.mean(batch) for batch in batches]
    standard_deviations = [np.std(batch) for batch in batches]
    evaluation_episodes = np.arange(1, len(averages) + 1) * episodes_per_evaluation
    ax.errorbar(
        evaluation_episodes,
        averages,
        fmt="none",
        ecolor="#2ca02c",
        elinewidth=1.5,
        capsize=4,
        yerr=standard_deviations,
        alpha=0.55,
        zorder=1,
    )
    ax.plot(
        evaluation_episodes,
        averages,
        color="#2ca02c",
        marker="o",
        markerfacecolor="white",
        markeredgewidth=2,
        linewidth=2,
        label="DQN Evaluation Mean ± 1 SD",
        zorder=2,
    )

    colors = ["#1f77b4", "#ff7f0e"]
    for (label, path), color in zip(baseline_paths.items(), colors):
        scores = load_scores(path)
        if not scores:
            raise ValueError(f"No games found in {path}")
        mean = np.mean(scores)
        standard_deviation = np.std(scores)
        ax.axhline(
            mean,
            color=color,
            linestyle="--",
            linewidth=2,
            label=f"{label}: {mean:,.0f} ± {standard_deviation:,.0f}",
        )
        ax.axhspan(
            mean - standard_deviation,
            mean + standard_deviation,
            color=color,
            alpha=0.07,
        )

    ax.set_title("DQN Evaluation Progress vs. Other Bot Means", fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Score")
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
    )
    ax.grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_path, dpi=160)
    print("saved", output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dqn", default=DEFAULT_DQN_PATH, help="Path to DQN game CSV")
    parser.add_argument("--random", default=DEFAULT_BASELINES["Random mean"])
    parser.add_argument("--heuristic", default=DEFAULT_BASELINES["Heuristic mean"])
    parser.add_argument(
        "--eval-games",
        type=int,
        default=500,
        help="Number of DQN games in each evaluation (default: 500)",
    )
    parser.add_argument(
        "--episodes-per-eval",
        type=int,
        default=2000,
        help="Training episodes between evaluations (default: 2000)",
    )
    parser.add_argument("-o", "--out", default="outputs/dqn_progress.png")
    args = parser.parse_args()

    plot(
        args.dqn,
        {"Random mean": args.random, "Heuristic mean": args.heuristic},
        args.eval_games,
        args.episodes_per_eval,
        args.out,
    )


if __name__ == "__main__":
    main()
