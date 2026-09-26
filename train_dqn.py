import json
import os
import random
import argparse
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from game import Game2048Env, to_value
from logger import log_game

WEIGHTS_PATH = "dqn_weights.npz"
BEST_WEIGHTS_PATH = "dqn_weights_best.npz"
BEST_SCORE_PATH = "dqn_weights_best.json"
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


def select_actions(qnet, envs, epsilon):
    """Choose actions for several environments with one batched network call."""
    actions = [None] * len(envs)
    greedy_indices = []
    greedy_valid_actions = []

    for index, env in enumerate(envs):
        valid = env.get_valid_actions()
        if not valid:
            continue
        if random.random() < epsilon:
            actions[index] = random.choice(valid)
        else:
            greedy_indices.append(index)
            greedy_valid_actions.append(valid)

    if greedy_indices:
        states = torch.from_numpy(
            np.stack([encode(envs[index].board) for index in greedy_indices])
        )
        with torch.inference_mode():
            q_values = qnet(states).numpy()
        for q, index, valid in zip(q_values, greedy_indices, greedy_valid_actions):
            actions[index] = max(valid, key=lambda action: q[action])

    return actions


def optimize(qnet, target, buffer, priority_buffer, optimizer, batch_size, gamma):
    priority_count = min(batch_size // 4, len(priority_buffer))
    batch = random.sample(priority_buffer, priority_count) if priority_count else []
    batch += random.sample(buffer, batch_size - priority_count)
    states, actions, rewards, next_states, dones, next_valids = zip(*batch)

    states = torch.from_numpy(np.array(states))
    actions = torch.tensor(actions).long()
    rewards = torch.tensor(rewards, dtype=torch.float32)
    next_states = torch.from_numpy(np.array(next_states))
    dones = torch.tensor(dones, dtype=torch.float32)
    next_valids = torch.from_numpy(np.array(next_valids))

    q_values = qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_online = qnet(next_states).masked_fill(~next_valids, -1e9)
        next_actions = next_q_online.argmax(1)
        next_q = target(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        target_q = rewards + gamma * next_q * (1 - dones)

    loss = nn.functional.smooth_l1_loss(q_values, target_q)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(qnet.parameters(), max_norm=10.0)
    optimizer.step()


def save_weights(qnet, path=WEIGHTS_PATH):
    state_dict = qnet.state_dict()
    np.savez(
        path,
        w_conv_local=state_dict["conv_local.weight"].numpy(), b_conv_local=state_dict["conv_local.bias"].numpy(),
        w_conv_row=state_dict["conv_row.weight"].numpy(), b_conv_row=state_dict["conv_row.bias"].numpy(),
        w_conv_col=state_dict["conv_col.weight"].numpy(), b_conv_col=state_dict["conv_col.bias"].numpy(),
        w_fc1=state_dict["fc1.weight"].numpy(), b_fc1=state_dict["fc1.bias"].numpy(),
        w_fc2=state_dict["fc2.weight"].numpy(), b_fc2=state_dict["fc2.bias"].numpy(),
        w_fc3=state_dict["fc3.weight"].numpy(), b_fc3=state_dict["fc3.bias"].numpy(),
    )


def load_weights(qnet, path=WEIGHTS_PATH):
    d = np.load(path)
    state_dict = {
        "conv_local.weight": torch.tensor(d["w_conv_local"]), "conv_local.bias": torch.tensor(d["b_conv_local"]),
        "conv_row.weight": torch.tensor(d["w_conv_row"]), "conv_row.bias": torch.tensor(d["b_conv_row"]),
        "conv_col.weight": torch.tensor(d["w_conv_col"]), "conv_col.bias": torch.tensor(d["b_conv_col"]),
        "fc1.weight": torch.tensor(d["w_fc1"]), "fc1.bias": torch.tensor(d["b_fc1"]),
        "fc2.weight": torch.tensor(d["w_fc2"]), "fc2.bias": torch.tensor(d["b_fc2"]),
        "fc3.weight": torch.tensor(d["w_fc3"]), "fc3.bias": torch.tensor(d["b_fc3"]),
    }
    qnet.load_state_dict(state_dict)


def load_best_score():
    if os.path.exists(BEST_SCORE_PATH):
        with open(BEST_SCORE_PATH) as f:
            return json.load(f)["mean_score"]
    return float("-inf")


def save_best_score(mean_score):
    with open(BEST_SCORE_PATH, "w") as f:
        json.dump({"mean_score": mean_score}, f)


def evaluate(qnet, games=500, num_envs=4):
    scores = []
    envs = [Game2048Env() for _ in range(min(num_envs, games))]
    starts = []
    for env in envs:
        env.reset()
        starts.append(time.time())
    while len(scores) < games:
        actions = select_actions(qnet, envs, epsilon=0.0)
        for index, (env, action) in enumerate(zip(envs, actions)):
            done = action is None
            if not done:
                _, _, done, _ = env.step(action)
            if not done:
                continue

            elapsed = time.time() - starts[index]
            scores.append(env.score)
            log_game(OUTPUT_PATH, "dqn", env.score, to_value(env.board.max()), env.steps, elapsed)
            if len(scores) == games:
                break
            env.reset()
            starts[index] = time.time()

    return scores


def train(
    episodes,
    time_budget_seconds,
    start_epsilon,
    resume=False,
    num_envs=4,
    updates_per_rollout=1,
    eval_every=2000,
    eval_games=500,
    lr_drop_every=20000,
    lr_drop_factor=0.5,
    epsilon_kick_every=20000,
    epsilon_kick_value=0.3,
):
    qnet = QNet()

    if resume and os.path.exists(WEIGHTS_PATH):
        load_weights(qnet)

    target = QNet()
    target.load_state_dict(qnet.state_dict())
    optimizer = optim.Adam(qnet.parameters(), lr=1e-3)

    buffer = deque(maxlen=100000)
    priority_buffer = deque(maxlen=20000)
    batch_size = 64
    learning_starts = 2000
    gamma = 0.99
    epsilon = start_epsilon
    epsilon_min = 0.05
    epsilon_decay = 0.99985
    sync_every = 3000
    step_count = 0

    start = time.time()
    ep = 0
    scores = []
    envs = [Game2048Env() for _ in range(num_envs)]
    for env in envs:
        env.reset()
    next_log_episode = 100
    next_eval_episode = eval_every
    next_lr_drop_episode = lr_drop_every
    next_epsilon_kick_episode = epsilon_kick_every
    best_mean_score = load_best_score()

    while ep < episodes and time.time() - start < time_budget_seconds:
        actions = select_actions(qnet, envs, epsilon)
        sync_due = False

        for env, action in zip(envs, actions):
            if action is None:
                env.reset()
                continue
            state = encode(env.board)
            prev_max = env.board.max()
            _, reward, done, _ = env.step(action)
            next_state = encode(env.board)
            next_valid = valid_mask(env)

            merge_reward = reward / 4.0
            milestone_bonus = to_value(env.board.max()) if env.board.max() > prev_max else 0.0
            shaped_reward = merge_reward + milestone_bonus

            transition = (state, action, shaped_reward, next_state, float(done), next_valid)
            buffer.append(transition)
            if milestone_bonus > 0:
                priority_buffer.append(transition)
            step_count += 1
            if step_count % sync_every == 0:
                sync_due = True
            if done:
                scores.append(env.score)
                ep += 1
                epsilon = max(epsilon_min, epsilon * epsilon_decay)
                env.reset()

        if len(buffer) >= learning_starts:
            for _ in range(updates_per_rollout):
                optimize(qnet, target, buffer, priority_buffer, optimizer, batch_size, gamma)
        if sync_due:
            target.load_state_dict(qnet.state_dict())

        while ep >= next_log_episode:
            recent = scores[-100:]
            print(f"Episode: {next_log_episode:>7} | train | Mean Score: {np.mean(recent):>8.1f} | std: {np.std(recent):>7.1f} | Max: {np.max(recent):>7.0f} | Epsilon: {epsilon:.3f}")
            next_log_episode += 100

        while ep >= next_eval_episode:
            eval_scores = evaluate(qnet, games=eval_games, num_envs=num_envs)
            mean_score = np.mean(eval_scores)
            print(f"Episode: {next_eval_episode:>7} | eval | Mean Score: {mean_score:>8.1f} | std: {np.std(eval_scores):>7.1f} | Max: {np.max(eval_scores):>7.0f}")
            save_weights(qnet)
            if mean_score > best_mean_score:
                best_mean_score = mean_score
                save_weights(qnet, BEST_WEIGHTS_PATH)
                save_best_score(best_mean_score)
                print(f"Episode: {next_eval_episode:>7} | new best mean {best_mean_score:.1f}, saved to {BEST_WEIGHTS_PATH}")
            next_eval_episode += eval_every

        while ep >= next_lr_drop_episode:
            for group in optimizer.param_groups:
                group["lr"] *= lr_drop_factor
            print(f"Episode: {next_lr_drop_episode:>7} | lr dropped to {optimizer.param_groups[0]['lr']:.2e}")
            next_lr_drop_episode += lr_drop_every

        while ep >= next_epsilon_kick_episode:
            epsilon = max(epsilon, epsilon_kick_value)
            print(f"Episode: {next_epsilon_kick_episode:>7} | epsilon kicked to {epsilon:.3f}")
            next_epsilon_kick_episode += epsilon_kick_every

    save_weights(qnet)
    return ep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the 2048 DQN agent.")
    parser.add_argument("start_epsilon", nargs="?", type=float, default=1.0)
    parser.add_argument("budget", nargs="?", type=float, default=480)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Load dqn_weights.npz before training instead of starting fresh.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=6,
        help="PyTorch CPU threads for batched learning updates (default: 6).",
    )
    parser.add_argument("--envs", type=int, default=4, help="Parallel environments per rollout (default: 4).")
    parser.add_argument(
        "--updates-per-rollout",
        type=int,
        default=1,
        help="Gradient updates after each vectorized rollout (default: 1).",
    )
    parser.add_argument("--eval-every", type=int, default=2000, help="Episodes between evaluations (default: 2000).")
    parser.add_argument("--eval-games", type=int, default=500, help="Games in each evaluation (default: 500).")
    parser.add_argument("--lr-drop-every", type=int, default=20000, help="Episodes between learning rate drops (default: 20000).")
    parser.add_argument("--lr-drop-factor", type=float, default=0.5, help="Multiplier applied to the learning rate on each drop (default: 0.5).")
    parser.add_argument("--epsilon-kick-every", type=int, default=20000, help="Episodes between epsilon kicks (default: 20000).")
    parser.add_argument("--epsilon-kick-value", type=float, default=0.3, help="Epsilon floor applied on each kick (default: 0.3).")
    args = parser.parse_args()

    if min(args.cpu_threads, args.envs, args.updates_per_rollout, args.eval_every, args.eval_games) < 1:
        parser.error("Thread, environment, update, and evaluation counts must be at least 1")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.cpu_threads)
    print(f"Using {args.cpu_threads} PyTorch CPU threads")

    episodes_run = train(
        episodes=100000,
        time_budget_seconds=args.budget,
        start_epsilon=args.start_epsilon,
        resume=args.resume,
        num_envs=args.envs,
        updates_per_rollout=args.updates_per_rollout,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        lr_drop_every=args.lr_drop_every,
        lr_drop_factor=args.lr_drop_factor,
        epsilon_kick_every=args.epsilon_kick_every,
        epsilon_kick_value=args.epsilon_kick_value,
    )
    print(f"trained for {episodes_run} episodes, weights saved to {WEIGHTS_PATH}")
