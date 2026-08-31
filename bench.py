import argparse
import os
import time

from game import Game2048Env, to_value
from random_agent import choose_action as random_choose
from heuristic_agent import choose_action as heuristic_choose
from dqn_agent import choose_action as dqn_choose
from logger import log_game

OUTPUT_DIR = "outputs"

AGENTS = {
    "random": random_choose,
    "heuristic": heuristic_choose,
    "dqn": dqn_choose,
}


def run_episode(agent_name):
    env = Game2048Env()
    env.reset()
    choose_action = AGENTS[agent_name]

    start = time.perf_counter()

    while not env.is_game_over():
        action = choose_action(env)

        if action is None:
            break

        env.step(action)

    elapsed = time.perf_counter() - start

    log_path = os.path.join(OUTPUT_DIR, f"{agent_name}_games.csv")
    log_game(log_path, agent_name, env.score, to_value(env.board.max()), env.steps, elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", type=int, nargs="?", default=10000)
    parser.add_argument("--agent", choices=AGENTS.keys(), default=None)
    args = parser.parse_args()

    agent_names = [args.agent] if args.agent else AGENTS.keys()

    for agent_name in agent_names:
        for i in range(args.episodes):
            run_episode(agent_name)

            if (i + 1) % 500 == 0:
                print(agent_name, i + 1, "/", args.episodes)

        print(agent_name, "done")


if __name__ == "__main__":
    main()
