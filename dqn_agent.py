import numpy as np

WEIGHTS_PATH = "dqn_weights.npz"
_weights = None


def load_weights():
    global _weights

    if _weights is None:
        _weights = np.load(WEIGHTS_PATH)

    return _weights


def relu(x):
    return np.maximum(0, x)


def q_values(board):
    w = load_weights()
    x = board.flatten().astype(np.float32) / 15.0

    h1 = relu(x @ w["w1"].T + w["b1"])
    h2 = relu(h1 @ w["w2"].T + w["b2"])
    return h2 @ w["w3"].T + w["b3"]


def choose_action(env):
    valid_actions = env.get_valid_actions()

    if not valid_actions:
        return None

    q = q_values(env.board)
    return max(valid_actions, key=lambda a: q[a])
