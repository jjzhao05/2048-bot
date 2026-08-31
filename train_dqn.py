import os
import random
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from game import Game2048Env, to_value
from logger import log_game

WEIGHTS_PATH = "dqn_weights.npz"
OUTPUT_PATH = "outputs/dqn_games.csv"
NUM_CHANNELS = 18


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_local = nn.Conv2d(NUM_CHANNELS, 128, kernel_size=2)
        self.conv_row = nn.Conv2d(NUM_CHANNELS, 128, kernel_size=(1, 4))
        self.conv_col = nn.Conv2d(NUM_CHANNELS, 128, kernel_size=(4, 1))
        self.fc1 = nn.Linear(128 * 3 * 3 + 128 * 4 + 128 * 4, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 4)

    def forward(self, x):
        local = torch.relu(self.conv_local(x)).flatten(1)
        row = torch.relu(self.conv_row(x)).flatten(1)
        col = torch.relu(self.conv_col(x)).flatten(1)
        x = torch.cat([local, row, col], dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def encode(board):
    x = np.zeros((NUM_CHANNELS, 4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            x[board[r, c], r, c] = 1.0
    return x


def valid_mask(env):
    mask = np.zeros(4, dtype=bool)
    for a in env.get_valid_actions():
        mask[a] = True
    return mask


def select_action(qnet, env, epsilon):
    valid = env.get_valid_actions()

    if not valid:
        return None

    if random.random() < epsilon:
        return random.choice(valid)

    with torch.no_grad():
        state = torch.tensor(encode(env.board)).unsqueeze(0)
        q = qnet(state).squeeze(0).numpy()

    q_valid = {a: q[a] for a in valid}
    return max(q_valid, key=q_valid.get)


def save_weights(qnet):
    state_dict = qnet.state_dict()
    np.savez(
        WEIGHTS_PATH,
        w_conv_local=state_dict["conv_local.weight"].numpy(), b_conv_local=state_dict["conv_local.bias"].numpy(),
        w_conv_row=state_dict["conv_row.weight"].numpy(), b_conv_row=state_dict["conv_row.bias"].numpy(),
        w_conv_col=state_dict["conv_col.weight"].numpy(), b_conv_col=state_dict["conv_col.bias"].numpy(),
        w_fc1=state_dict["fc1.weight"].numpy(), b_fc1=state_dict["fc1.bias"].numpy(),
        w_fc2=state_dict["fc2.weight"].numpy(), b_fc2=state_dict["fc2.bias"].numpy(),
        w_fc3=state_dict["fc3.weight"].numpy(), b_fc3=state_dict["fc3.bias"].numpy(),
    )


def load_weights(qnet):
    d = np.load(WEIGHTS_PATH)
    state_dict = {
        "conv_local.weight": torch.tensor(d["w_conv_local"]), "conv_local.bias": torch.tensor(d["b_conv_local"]),
        "conv_row.weight": torch.tensor(d["w_conv_row"]), "conv_row.bias": torch.tensor(d["b_conv_row"]),
        "conv_col.weight": torch.tensor(d["w_conv_col"]), "conv_col.bias": torch.tensor(d["b_conv_col"]),
        "fc1.weight": torch.tensor(d["w_fc1"]), "fc1.bias": torch.tensor(d["b_fc1"]),
        "fc2.weight": torch.tensor(d["w_fc2"]), "fc2.bias": torch.tensor(d["b_fc2"]),
        "fc3.weight": torch.tensor(d["w_fc3"]), "fc3.bias": torch.tensor(d["b_fc3"]),
    }
    qnet.load_state_dict(state_dict)


def evaluate(qnet, games=50):
    scores = []

    for _ in range(games):
        env = Game2048Env()
        env.reset()
        done = False
        start = time.time()

        while not done:
            action = select_action(qnet, env, epsilon=0.0)

            if action is None:
                break

            _, _, done, _ = env.step(action)

        elapsed = time.time() - start
        scores.append(env.score)
        log_game(OUTPUT_PATH, "dqn", env.score, to_value(env.board.max()), env.steps, elapsed)

    return scores


def train(episodes, time_budget_seconds, start_epsilon):
    qnet = QNet()

    if os.path.exists(WEIGHTS_PATH):
        load_weights(qnet)

    target = QNet()
    target.load_state_dict(qnet.state_dict())
    optimizer = optim.Adam(qnet.parameters(), lr=1e-3)

    buffer = deque(maxlen=20000)
    batch_size = 64
    gamma = 0.99
    epsilon = start_epsilon
    epsilon_min = 0.05
    epsilon_decay = 0.99995
    sync_every = 500
    step_count = 0

    start = time.time()
    ep = 0
    scores = []
    env = Game2048Env()

    while ep < episodes and time.time() - start < time_budget_seconds:
        env.reset()
        done = False

        while not done:
            action = select_action(qnet, env, epsilon)

            if action is None:
                break

            state = encode(env.board)
            prev_max = env.board.max()
            _, reward, done, _ = env.step(action)
            next_state = encode(env.board)
            next_valid = valid_mask(env)

            merge_reward = reward / 4.0
            milestone_bonus = env.board.max() if env.board.max() > prev_max else 0.0
            shaped_reward = merge_reward + milestone_bonus

            buffer.append((state, action, shaped_reward, next_state, float(done), next_valid))

            if len(buffer) >= batch_size:
                batch = random.sample(buffer, batch_size)
                states, actions, rewards, next_states, dones, next_valids = zip(*batch)

                states = torch.tensor(np.array(states))
                actions = torch.tensor(actions).long()
                rewards = torch.tensor(rewards, dtype=torch.float32)
                next_states = torch.tensor(np.array(next_states))
                dones = torch.tensor(dones, dtype=torch.float32)
                next_valids = torch.tensor(np.array(next_valids))

                q_values = qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q_online = qnet(next_states).masked_fill(~next_valids, -1e9)
                    next_actions = next_q_online.argmax(1)
                    next_q = target(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                    target_q = rewards + gamma * next_q * (1 - dones)

                loss = nn.functional.smooth_l1_loss(q_values, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            step_count += 1

            if step_count % sync_every == 0:
                target.load_state_dict(qnet.state_dict())

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        ep += 1
        scores.append(env.score)

        if ep % 100 == 0:
            recent = scores[-100:]
            print(f"ep {ep:>7}  train  mean {np.mean(recent):>8.1f}  std {np.std(recent):>7.1f}  max {np.max(recent):>7.0f}  eps {epsilon:.3f}")

        if ep % 500 == 0:
            eval_scores = evaluate(qnet)
            print(f"ep {ep:>7}  eval   mean {np.mean(eval_scores):>8.1f}  std {np.std(eval_scores):>7.1f}  max {np.max(eval_scores):>7.0f}")
            save_weights(qnet)

    save_weights(qnet)
    return ep


if __name__ == "__main__":
    start_epsilon = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 480

    episodes_run = train(episodes=100000, time_budget_seconds=budget, start_epsilon=start_epsilon)
    print(f"trained for {episodes_run} episodes, weights saved to {WEIGHTS_PATH}")
