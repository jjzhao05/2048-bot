import numpy as np

WEIGHTS_PATH = "dqn_weights.npz"
NUM_CHANNELS = 18
_weights = None


def load_weights():
    global _weights

    if _weights is None:
        _weights = np.load(WEIGHTS_PATH)

    return _weights


def relu(x):
    return np.maximum(0, x)


def encode(board):
    x = np.zeros((NUM_CHANNELS, 4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            x[board[r, c], r, c] = 1.0
    return x


def conv2d(x, w, b):
    c_out, c_in, kh, kw = w.shape
    _, h, wid = x.shape
    oh = h - kh + 1
    ow = wid - kw + 1
    out = np.zeros((c_out, oh, ow), dtype=np.float32)

    for i in range(oh):
        for j in range(ow):
            patch = x[:, i:i + kh, j:j + kw]
            out[:, i, j] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b

    return out


def q_values(board):
    w = load_weights()
    x = encode(board)

    local = relu(conv2d(x, w["w_conv_local"], w["b_conv_local"])).flatten()
    row = relu(conv2d(x, w["w_conv_row"], w["b_conv_row"])).flatten()
    col = relu(conv2d(x, w["w_conv_col"], w["b_conv_col"])).flatten()

    h = np.concatenate([local, row, col])
    h = relu(h @ w["w_fc1"].T + w["b_fc1"])
    h = relu(h @ w["w_fc2"].T + w["b_fc2"])
    return h @ w["w_fc3"].T + w["b_fc3"]


def choose_action(env):
    valid_actions = env.get_valid_actions()

    if not valid_actions:
        return None

    q = q_values(env.board)
    return max(valid_actions, key=lambda a: q[a])
